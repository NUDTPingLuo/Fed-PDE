"""Experiment B: can solution geometry predict gradient disagreement on unseen pools?"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

from experiment import make_task, model_spec
from geometry_main import (ROOT, array_hash, load_json, make_initialized_model, plan,
                           signature, source_hash, write_json)
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.matched_geometry import hist_profiles
from util.partitioning import (client_bin_count_matrix, cluster_solution_responses,
                               mean_pairwise_transport)


FAMILIES = ('random', 'low_frequency', 'high_frequency', 'raw_direction')
INPUT = ('input_w1', 'low_w1', 'high_w1', 'input_bin_w1')
MODELS = {
    'constant': (),
    'input': INPUT,
    'input_and_counts': INPUT + ('solution_tv', 'solution_entropy'),
    'plus_solution_w1': INPUT + ('solution_tv', 'solution_entropy', 'solution_bin_w1'),
    'shuffled_geometry': INPUT + ('solution_tv', 'solution_entropy', 'shuffled_bin_w1'),
    'full_solution_reference': INPUT + ('solution_tv', 'solution_entropy', 'full_solution_w1'),
}


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['burgers', 'darcy'], required=True)
    p.add_argument('--stage', choices=['partition', 'probe', 'evaluate', 'all'], default='all')
    p.add_argument('--device', default='auto')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'results' / 'experiment_b')
    p.add_argument('--data-path', type=Path, help='Darcy HDF5 only')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(argv)
    if a.task == 'burgers' and a.data_path:
        p.error('--data-path is for Darcy')
    return a


def design(a):
    g = SimpleNamespace(**vars(a), viscosity=.005, rounds=None)
    base, knobs, sizes, _ = plan(g)
    d = dict(version=1, task=a.task, smoke=a.smoke, base=base,
             n=32 if a.smoke else (800 if a.task == 'burgers' else 400),
             clients=sizes[2], bins=sizes[3], batch=knobs['batch_size'],
             dev=2 if a.smoke else 5, held=1 if a.smoke else 5,
             per_family=2 if a.smoke else 12, input_match_tol=.02,
             ridge_penalty=1., root_seed=194027, families=list(FAMILIES),
             source=source_hash(['experiment_b.py', 'geometry_main.py', 'experiment.py',
                                 'operator_tasks/tasks.py', 'real_world/models.py',
                                 'util/input_matched_geometry.py', 'util/partitioning.py',
                                 'util/matched_geometry.py', 'util/torch_training.py', 'sb_cfo/core.py']))
    return d, a.output_dir / ('smoke' if a.smoke else 'formal') / a.task


def rng_seed(d, pool, stream):
    return int(np.random.SeedSequence([d['root_seed'], pool, stream]).generate_state(1)[0])


def field(d, pool, target=False, x=None):
    """Partition calls only the input branch (not even a read of Darcy pressure)."""
    if d['task'] == 'burgers':
        task = make_task(d['base'])
        if target:
            return task.solve_batch(x)
        return task.sample_conditions(d['n'], rng_seed(d, pool, 1)), []
    import h5py
    cfg = d['base']['dataset']
    with h5py.File(cfg['path'], 'r') as f:
        total = len(f['nu'])
        if (d['dev'] + d['held']) * d['n'] > total:
            raise ValueError('Insufficient disjoint Darcy cases for this protocol')
        ids = np.random.default_rng(d['root_seed']).permutation(total).reshape(-1)
        ids = np.sort(ids[pool*d['n']:(pool+1)*d['n']])
        ds = f['tensor' if target else 'nu']
        if len(ds) != total:
            raise ValueError('Mismatched Darcy input/target case counts')
        stride = cfg['spatial_stride']
        if ds.ndim == 4 and (target or ds.shape[1] == 1):
            val = ds[ids, -1, ::stride, ::stride]
        elif ds.ndim == 3:
            val = ds[ids, ::stride, ::stride]
        else:
            raise ValueError(f'Unexpected Darcy field layout {ds.shape}')
    val = np.asarray(val, dtype=np.float32)[:, None]
    return val if target else (val, ids.tolist())


def bands(x):
    """Signed Fourier fields, split at median nonzero radial grid frequency."""
    spatial = x if x.ndim == 2 else x[:, 0]
    shape = spatial.shape[1:]
    axes = tuple(range(1, spatial.ndim))
    freq = np.meshgrid(*(np.fft.fftfreq(n) for n in shape), indexing='ij', sparse=True)
    radius = np.sqrt(sum(f*f for f in freq))
    mask = radius <= np.median(radius[radius > 0])
    low = np.fft.ifftn(np.fft.fftn(spatial, axes=axes) * mask, axes=axes).real
    return low.reshape(len(x), -1), (spatial-low).reshape(len(x), -1)


def assignments(x, low, high, d, pool):
    rng = np.random.default_rng(rng_seed(d, pool, 2))
    raw = x.reshape(len(x), -1)
    views = dict(low_frequency=low, high_frequency=high, raw_direction=raw)
    seen = set()
    for fam in FAMILIES:
        for rep in range(d['per_family']):
            for _ in range(100):
                score = rng.normal(size=len(x))
                if fam != 'random':
                    v = views[fam]
                    proj = v @ rng.normal(size=v.shape[1])
                    if proj.std() < 1e-12:
                        raise ValueError(f'Degenerate input projection: {fam}')
                    noise = (0., .35, .8, 1.6)[rep % 4]
                    score = (proj-proj.mean()) / proj.std() + noise * score
                groups = np.sort(np.argsort(score).reshape(d['clients'], -1), axis=1)
                token = tuple(sorted(tuple(g) for g in groups))
                if token not in seen:
                    seen.add(token)
                    break
            else:
                raise ValueError('Unable to generate unique partitions')
            yield fam, rep, groups


def bin_stats(book, groups):
    counts = client_bin_count_matrix(book.labels, groups, len(book.centroids))
    tv, _, ent = hist_profiles(counts)
    return tv, float(ent.mean()), mean_pairwise_transport(
        counts / counts.sum(1, keepdims=True), book.response_cost)


def matched(rows, tolerance):
    """Disjoint low/high-frequency pairs matched on raw input W1 alone."""
    edges = sorted((abs(a['input_w1']-b['input_w1']), i, j)
                   for i, a in enumerate(rows) if a['family'] == 'low_frequency'
                   for j, b in enumerate(rows) if b['family'] == 'high_frequency')
    used, pairs = set(), []
    for gap, i, j in edges:
        if gap <= tolerance and i not in used and j not in used:
            pairs.append([i, j])
            used.update([i, j])
    return pairs


def freeze(d, pool):
    x, ids = field(d, pool)
    low, high = bands(x)
    costs = [normalized_input_cost(v) for v in (x, low, high)]
    book = cluster_solution_responses(x.reshape(len(x), -1), d['bins'], rng_seed(d, pool, 3))
    rows = []
    for fam, rep, g in assignments(x, low, high, d, pool):
        measures = [float(input_profile(c, g).mean()) for c in costs]
        rows.append(dict(id=len(rows), family=fam, rep=rep, groups=g.tolist(),
                         **dict(zip(INPUT, measures+[bin_stats(book, g)[2]]))))
    return dict(pool=pool, protocol=signature(d), input_hash=array_hash(x), source_ids=ids,
                rows=rows, matched_pairs=matched(rows, d['input_match_tol']))


def normalize(v):
    return (v-v.mean()) / max(float(v.std()), 1e-6)


def measure(a, d, pool, f):
    from real_world.training import resolve_device
    from sb_cfo.core import ClientShard, mean_gradient
    x, ids = field(d, pool)
    if array_hash(x) != f['input_hash'] or ids != f['source_ids']:
        raise ValueError('Training inputs differ from the frozen design')
    y = field(d, pool, True, x)
    book = cluster_solution_responses(y.reshape(len(x), -1), d['bins'], rng_seed(d, pool, 4))
    ycost = normalized_input_cost(y)
    # One random reassignment of centroids per pool, shared by all partitions.
    rng = np.random.default_rng(rng_seed(d, pool, 6))
    perm = rng.permutation(d['bins'])
    while np.array_equal(perm, np.arange(d['bins'])):
        perm = rng.permutation(d['bins'])
    shuffled_cost = book.response_cost[np.ix_(perm, perm)]
    data = {}
    if a.task == 'darcy':
        x, y = normalize(x), normalize(y)
    else:
        data['spec'] = model_spec(d['base'], make_task(d['base']))
    data.update(train_x=x, train_y=y)
    dev = resolve_device(a.device)
    model = make_initialized_model(a, d['base'], data, rng_seed(d, pool, 5)).to(dev)
    shard = ClientShard(x, y, book.labels)
    grad = lambda ids: mean_gradient(model, shard, ids, d['batch'], dev).double()
    global_g = grad(np.arange(len(x)))
    result = []
    for r in f['rows']:
        groups = np.array(r['groups'])
        var, energy = 0., 0.
        for group in groups:
            g = grad(group)
            var += float((g-global_g).square().sum())
            energy += float(g.square().sum())
        if energy <= 1e-24:
            raise ValueError('Gradient energy too small for normalization')
        tv, entropy, w1 = bin_stats(book, groups)
        hist = client_bin_count_matrix(book.labels, groups, d['bins']) / groups.shape[1]
        result.append(dict(pool=pool, **{k:v for k,v in r.items() if k != 'groups'},
                           solution_tv=tv, solution_entropy=entropy, solution_bin_w1=w1,
                           shuffled_bin_w1=mean_pairwise_transport(hist, shuffled_cost),
                           full_solution_w1=float(input_profile(ycost, groups).mean()),
                           gradient_disagreement=var / energy))
        if (r['id']+1) % 8 == 0:
            print(f"pool {pool}: probed {r['id']+1}/{len(f['rows'])}", flush=True)
    return dict(freeze_hash=signature(f), device=str(dev), target_hash=array_hash(y),
                centroid_permutation=perm.tolist(), rows=result)


def predict(train, test, keys, penalty):
    y = np.array([r['gradient_disagreement'] for r in train])
    if not keys:
        return np.full(len(test), y.mean())
    def matrix(rows):
        return np.array([[r[k] for k in keys] for r in rows])
    X, T = matrix(train), matrix(test)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.
    X, T = (X-mu)/sd, (T-mu)/sd
    coef = np.linalg.solve(X.T @ X + penalty*np.eye(len(keys)), X.T @ (y-y.mean()))
    return y.mean() + T @ coef


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(d, out, freezes, probes):
    rows = [r for probe in probes for r in probe['rows']]
    train = [r for r in rows if r['pool'] < d['dev']]
    test = [r.copy() for r in rows if r['pool'] >= d['dev']]
    for name, keys in MODELS.items():
        for row, value in zip(test, predict(train, test, keys, d['ridge_penalty'])):
            row['pred_'+name] = float(value)
    metrics = []
    for pool in range(d['dev'], d['dev']+d['held']):
        sub = [r for r in test if r['pool'] == pool]
        y = np.array([r['gradient_disagreement'] for r in sub])
        row = dict(pool=pool)
        for name in MODELS:
            pred = np.array([r['pred_'+name] for r in sub])
            row['mae_'+name] = float(abs(y-pred).mean())
            row['spearman_'+name] = (float(spearmanr(y,pred)[0])
                                     if np.ptp(pred) and np.ptp(y) else None)
        row['gain'] = row['mae_input_and_counts']-row['mae_plus_solution_w1']
        pairs = freezes[pool]['matched_pairs']
        row['n_matched_pairs'] = len(pairs)
        # Auxiliary contrast prediction; endpoints were selected before probing.
        for name in ('input_and_counts', 'plus_solution_w1'):
            residual = np.array([r['pred_'+name] for r in sub])-y
            row['contrast_mae_'+name] = (float(np.mean([abs(residual[i]-residual[j])
                                                       for i,j in pairs])) if pairs else None)
        metrics.append(row)
    save_csv(out/'measurements.csv', rows)
    save_csv(out/'heldout_predictions.csv', test)
    save_csv(out/'heldout_by_pool.csv', metrics)
    gains = np.array([r['gain'] for r in metrics])
    summary = dict(primary='held-out MAE(input_and_counts) minus MAE(plus_solution_w1)',
                   mean_gain=float(gains.mean()), positive_pools=int(sum(gains>0)),
                   heldout_pools=len(gains), development_pools=d['dev'],
                   predictors={k:list(v) for k,v in MODELS.items()})
    write_json(out/'summary.json', summary)
    print(json.dumps(summary), flush=True)


def main(argv=None):
    a = cli(argv)
    d, out = design(a)
    meta = out/'protocol.json'
    if meta.exists():
        if signature(load_json(meta)) != signature(d):
            raise ValueError('Changed protocol/source/config: use a fresh --output-dir')
    elif a.stage in ('partition', 'all'):
        write_json(meta, d)
    else:
        raise ValueError('Run --stage partition first')
    pools = range(d['dev']+d['held'])
    freezes, probes = [], []
    for pool in pools:
        path = out/f'pool_{pool:02}_freeze.json'
        if not path.exists() and a.stage in ('partition', 'all'):
            print(f'Freezing input-only partitions for pool {pool} ...', flush=True)
            f = freeze(d, pool)
            write_json(path, dict(payload=f, digest=signature(f)))
        pack = load_json(path)
        f = pack['payload']
        if (signature(f)!=pack['digest'] or f['protocol']!=signature(d) or f['pool']!=pool):
            raise ValueError(f'Invalid frozen artifact: {path}')
        freezes.append(f)
    if a.stage == 'partition':
        return
    for pool, f in zip(pools, freezes):
        path = out/f'pool_{pool:02}_probe.json'
        if not path.exists() and a.stage in ('probe', 'all'):
            print(f'Measuring gradients for pool {pool} on {a.device} ...', flush=True)
            write_json(path, measure(a, d, pool, f))
        p = load_json(path)
        if p['freeze_hash'] != signature(f) or [r['id'] for r in p['rows']] != [r['id'] for r in f['rows']]:
            raise ValueError(f'Invalid or incomplete probe: {path}')
        probes.append(p)
    if a.stage in ('all', 'evaluate'):
        evaluate(d, out, freezes, probes)


if __name__ == '__main__':
    main()
