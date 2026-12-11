"""Frozen equal-capacity Burgers partitions, followed by paired FedAvg.

The partition stage has access only to reference and training examples.
It freezes both arms for every requested pool, or refuses downstream work.
"""
import argparse
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t as student_t

from best_val_main import Selector, relative_l2
from experiment import make_task, model_spec
from experiment_bin_control import allocate, predict_bins, seedof
from geometry_main import ROOT, SEEDS, array_hash, load_json, signature, source_hash, write_csv, write_json
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.io_utils import load_config

ARMS = ('low', 'high')
NS = 761219
DEPENDENCIES = [
    'experiment_fig2_fig3_bridge.py', 'config/config_burgers.yaml',
    'experiment.py', 'experiment_bin_control.py', 'geometry_main.py',
    'best_val_main.py', 'operator_tasks/tasks.py', 'util/partitioning.py',
    'util/input_matched_geometry.py', 'util/io_utils.py', 'util/torch_training.py',
    'util/schedules.py',
]


def protocol(a):
    cfg = load_config(ROOT / 'config/config_burgers.yaml')
    cfg.update(viscosity=.005, sampling_pool_size=400)
    if a.smoke:
        cfg.update(n_sensors=17, output_grid=17, sampling_pool_size=32, n_clients=4,
                   n_bins=4, n_rounds=2, n_test=8, model_width=8,
                   training_batch_size=4, min_client_samples=1)
    return dict(config=cfg, seeds=a.seeds or ([0] if a.smoke else list(SEEDS)),
                reference=32 if a.smoke else 160, validation=8 if a.smoke else 80,
                alphas=np.logspace(1, -2, 13).tolist(),
                candidates_per_cell=a.candidates_per_cell or (4 if a.smoke else 16),
                mean_tol=.04 if a.smoke else .01,
                profile_tol=.15 if a.smoke else .03,
                min_response_gap=.015 if a.smoke else .05,
                random_repeats=3, probe_repeats=1 if a.smoke else 3,
                check_every=1 if a.smoke else 20, smoke=a.smoke,
                primary='high minus low, validation-selected test relative L2 (pp)',
                probe='high minus low, variance of parameter changes after 5 local Adam steps',
                source=source_hash(DEPENDENCIES))


def pool(task, n, seed, role):
    x = task.sample_conditions(n, seedof(NS, seed, role))
    return x, task.solve_batch(x)


def validate_groups(groups, n, k):
    g = np.asarray(groups)
    if (g.shape != (k, n // k) or not np.issubdtype(g.dtype, np.integer)
            or not np.array_equal(np.sort(g.ravel()), np.arange(n))):
        raise ValueError('Each allocation must cover every training row exactly once at equal capacity.')
    return g


def choose_pair(profiles, responses, mean_tol, profile_tol, min_gap):
    """Gate on input geometry, maximize the exact full-response gap, break ties by index."""
    means = profiles.mean(axis=1)
    best, rank = None, None
    matched_mean = matched_profile = 0
    for i in range(len(means)-1):
        j = np.flatnonzero(np.abs(means[i+1:] - means[i]) <= mean_tol) + i + 1
        matched_mean += len(j)
        j = j[np.abs(profiles[j] - profiles[i]).mean(axis=1) <= profile_tol]
        matched_profile += len(j)
        if len(j):
            b = int(j[np.argmax(np.abs(responses[j] - responses[i]))])
            gap = float(abs(responses[b] - responses[i]))
            if rank is None or gap > rank:
                rank = gap
                best = (i, b) if responses[i] < responses[b] else (b, i)
    audit = dict(candidate_pairs=len(means)*(len(means)-1)//2, mean_matched=matched_mean,
                 profile_matched=matched_profile, best_response_gap=rank)
    return (best if rank is not None and rank >= min_gap and rank > 0 else None), audit


def freeze(path, content):
    if path.exists():
        if load_json(path) != content:
            raise ValueError(f'Frozen artifact differs: {path}; use a new --output-dir.')
    else:
        write_json(path, content)


def paths(root, seed):
    return root / f'seed_{seed}' / 'allocation.json'


def check_payload(payload, d, seed, train):
    if (payload['protocol'] != signature(d) or payload['seed'] != seed
            or payload['train_hashes'] != [array_hash(v) for v in train]):
        raise ValueError(f'Pool or protocol fingerprint mismatch for seed {seed}.')
    if payload['selected'] is not None:
        cfg = d['config']
        for arm in ARMS:
            validate_groups(payload['selected'][arm]['groups'], len(train[0]), cfg['n_clients'])


def freeze_seed(root, d, task, seed):
    cfg = d['config']
    n, k, b = (cfg[key] for key in ('sampling_pool_size', 'n_clients', 'n_bins'))
    path = paths(root, seed)
    train = pool(task, n, seed, 2)
    if path.exists():
        saved = load_json(path)
        check_payload(saved, d, seed, train)
        return saved
    ref = pool(task, d['reference'], seed, 1)
    xc, yc = [normalized_input_cost(v) for v in train]
    profiles, records, allocations = [], [], []
    random_labels = np.zeros(n, dtype=int)
    baseline = float(np.mean([input_profile(yc, allocate(random_labels, k, b, None,
                                                seedof(NS, seed, 8, r))).mean()
                             for r in range(d['random_repeats'])]))
    for axis, representation in enumerate(('input', 'solution')):
        labels = predict_bins(ref[axis], train[axis], b, seedof(NS, seed, 3, axis))
        for i, alpha in enumerate(d['alphas']):
            for rep in range(d['candidates_per_cell']):
                groups = validate_groups(
                    allocate(labels, k, b, alpha, seedof(NS, seed, 4, axis, i, rep)), n, k)
                # The allocator's row order reflects draw order. Shuffle positions
                # independently of the allocation rule before coupling mini-batch RNGs.
                order = np.random.default_rng(seedof(NS, seed, 5, axis, i, rep))
                groups = np.array([order.permutation(g) for g in groups])
                xp, yp = input_profile(xc, groups), input_profile(yc, groups)
                profiles.append(xp)
                records.append(dict(id=len(records), representation=representation, alpha=alpha,
                                    replicate=rep, input_w1=float(xp.mean()), response_w1=float(yp.mean()),
                                    response_shift=float(yp.mean()-baseline)))
                allocations.append(groups)
    p = np.asarray(profiles)
    pair, audit = choose_pair(p, np.asarray([r['response_w1'] for r in records]),
                              d['mean_tol'], d['profile_tol'], d['min_response_gap'])
    selected = None
    if pair is not None:
        selected = {arm: dict(records[j], groups=allocations[j].tolist(), input_profile=p[j].tolist())
                    for arm, j in zip(ARMS, pair)}
        a, b = pair
        audit.update(input_mean_gap=abs(records[a]['input_w1']-records[b]['input_w1']),
                     input_profile_mae=float(abs(p[a]-p[b]).mean()))
    payload = dict(seed=seed, protocol=signature(d), train_hashes=[array_hash(v) for v in train],
                   reference_hashes=[array_hash(v) for v in ref], random_response_w1=baseline,
                   audit=audit, selected=selected)
    write_csv(path.parent / 'candidates.csv', records)
    freeze(path, payload)
    return payload


def paired_summary(root, values, endpoint):
    d = np.asarray(values, dtype=float)
    n = len(d)
    h = student_t.ppf(.975, n-1)*d.std(ddof=1)/np.sqrt(n) if n > 1 else None
    write_csv(root, [dict(endpoint=endpoint, n_pools=n, high_minus_low=d.mean(),
                          positive_pools=int((d > 0).sum()),
                          ci95_low=None if h is None else d.mean()-h,
                          ci95_high=None if h is None else d.mean()+h)])


def probe(train, groups, spec, cfg, seed, repeats):
    import torch
    from util import torch_training as tr

    device = tr._device(spec)
    tr._configure_reproducibility(seed, device)
    x, y = [tr._tensor(v, device) for v in train]
    worker = tr._make_model(x, spec, seed, device)
    broadcast = {key: value.detach().clone() for key, value in worker.state_dict().items()}
    vector = lambda: torch.cat([p.detach().flatten() for p in worker.parameters()]).double()
    initial = vector()
    result = []
    for rep in range(repeats):
        deltas = []
        for i, g in enumerate(groups):
            worker.load_state_dict(broadcast)
            worker.train()
            opt = tr._make_optimizer(worker, 'adam', cfg['lr'])
            # Repeat 0 reproduces the first FedAvg round's batch-position streams.
            rng_seed = seed + 1009*(i+1) if rep == 0 else seedof(NS, seed, 9, rep, i)
            rng = np.random.RandomState(rng_seed)
            for positions in tr._step_batches(len(g), tr._batch_size(spec, len(g)), cfg['local_steps'], rng):
                ids = torch.as_tensor(g[positions], device=device, dtype=torch.long)
                opt.zero_grad(set_to_none=True)
                tr._loss_backward(worker, x[ids], y[ids], spec)
                opt.step()
            deltas.append(vector()-initial)
        deltas = torch.stack(deltas)
        value = float((deltas-deltas.mean(dim=0)).square().sum(dim=1).mean())
        if not np.isfinite(value):
            raise ValueError('Non-finite local update variance')
        result.append(value)
    return result


def fit_pair(folder, train, groups, task, spec, d, seed, identity, device):
    import torch
    from util import torch_training as tr

    path = folder / 'paired_training.json'
    runtime = dict(device=str(device), torch=torch.__version__, numpy=np.__version__,
                   scipy=scipy.__version__, python=platform.python_version())
    if path.exists():
        saved = load_json(path)
        if saved['identity'] != identity or saved['runtime'] != runtime:
            raise ValueError(f'Completed result does not match expected settings: {path}')
        if not all((folder / arm / name).is_file()
                   for arm in ARMS for name in ('best_val.pt', 'last.pt')):
            raise ValueError(f'Missing completed checkpoints in {folder}')
        return saved['rows']
    cfg = d['config']
    val = pool(task, d['validation'], seed, 6)
    x, y = train
    bs = cfg['training_batch_size']
    selectors = {}
    for arm in ARMS:
        dest = folder / arm
        dest.mkdir(exist_ok=True)
        select = Selector(dest, cfg['n_rounds'], d['check_every'],
                          lambda m: relative_l2(m, val, bs, (0., 1.)),
                          dict(seed=seed, arm=arm, allocation_id=identity))
        selectors[arm] = select
        print(f'seed {seed}, {arm}: training', flush=True)
        tr.fedavg_train([x[g] for g in groups[arm]], [y[g] for g in groups[arm]], cfg['n_rounds'],
                        cfg['local_steps'], cfg['lr'], cfg['optimizer'], spec, seed, on_round_end=select)
    # Load test fields only after both validation-based checkpoint selections.
    test = pool(task, cfg['n_test'], seed, 7)
    rows = {}
    for arm, select in selectors.items():
        model = tr._make_model(x, spec, seed, device)
        row = dict(best_round=select.best_round, best_val_l2=select.best,
                   validation_history=select.history)
        for name in ('best_val', 'last'):
            ckpt = torch.load(folder / arm / f'{name}.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(ckpt['state_dict'])
            row[name+'_test_l2'] = relative_l2(model, test, bs, (0., 1.))
        rows[arm] = row
    write_json(path, dict(identity=identity, runtime=runtime, rows=rows,
                          holdout_hashes={k: [array_hash(v) for v in group]
                                          for k, group in [('validation', val), ('test', test)]}))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['partition', 'probe', 'train', 'all'], default='partition')
    p.add_argument('--output-dir', type=Path, default=ROOT/'results/fig2_fig3_bridge')
    p.add_argument('--device', default='auto')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seeds', type=int, nargs='+', help='partition/all only; default is five paper seeds')
    p.add_argument('--candidates-per-cell', type=int, help='partition/all only; per alpha and representation')
    a = p.parse_args()
    if a.seeds and (len(set(a.seeds)) != len(a.seeds) or not all(0 <= s < 2**31 for s in a.seeds)):
        p.error('seeds must be unique, nonnegative signed 32-bit integers')
    if a.candidates_per_cell is not None and a.candidates_per_cell < 1:
        p.error('--candidates-per-cell must be positive')
    root = a.output_dir / ('smoke' if a.smoke else 'formal')
    manifest = root / 'protocol.json'
    gate = root / 'partition_gate.json'
    if a.stage in ('partition', 'all'):
        d = protocol(a)
        freeze(manifest, d)
        task = make_task(d['config'])
        results = [freeze_seed(root, d, task, s) for s in d['seeds']]
        audits = [dict(seed=r['seed'], accepted=r['selected'] is not None,
                       **{k:r['audit'].get(k) for k in ('candidate_pairs','mean_matched','profile_matched',
                                         'input_mean_gap','input_profile_mae','best_response_gap')})
                  for r in results]
        write_csv(root/'geometry_audit.csv', audits)
        write_csv(root/'geometry_arms.csv', [dict(seed=r['seed'], arm=arm,
                    **{k:v for k,v in r['selected'][arm].items() if k not in ('groups','input_profile')})
                    for r in results if r['selected'] for arm in ARMS])
        passed = all(r['selected'] is not None for r in results)
        freeze(gate, dict(passed=passed, allocations=[signature(r) for r in results]))
        print(f"Frozen qualifying pairs: {sum(a['accepted'] for a in audits)}/{len(audits)} -> {root}", flush=True)
        if not passed:
            raise SystemExit('At least one planned pool failed. See geometry_audit.csv. No training started.')
        if a.stage == 'partition':
            return
    elif a.seeds or a.candidates_per_cell is not None:
        p.error('probe/train read the frozen protocol; do not supply search options')
    if not gate.is_file():
        raise SystemExit('Run --stage partition first with the same output directory and smoke setting.')
    d = load_json(manifest)
    cfg = d['config']
    results = [load_json(paths(root, seed)) for seed in d['seeds']]
    expected = dict(passed=True, allocations=[signature(r) for r in results])
    if d['source'] != source_hash(DEPENDENCIES) or load_json(gate) != expected:
        raise SystemExit('Frozen protocol, code version or allocation gate mismatch. No training started.')
    from util import torch_training as tr
    task = make_task(cfg)
    spec = model_spec(dict(cfg, training_device=a.device), task)
    device = tr._device(spec)
    probe_rows, train_rows = [], []
    for allocation, s in zip(results, d['seeds']):
        train = pool(task, cfg['sampling_pool_size'], s, 2)
        check_payload(allocation, d, s, train)
        groups = {arm: np.asarray(allocation['selected'][arm]['groups']) for arm in ARMS}
        if a.stage in ('probe', 'all'):
            values = {arm: probe(train, groups[arm], spec, cfg, s, d['probe_repeats']) for arm in ARMS}
            for j, (lo, hi) in enumerate(zip(values['low'], values['high'])):
                probe_rows.append(dict(seed=s, repeat=j, low=lo, high=hi, high_minus_low=hi-lo))
        if a.stage in ('train', 'all'):
            r = fit_pair(paths(root, s).parent, train, groups, task, spec, d, s,
                         signature(allocation), device)
            for name in ('best_val', 'last'):
                lo, hi = (r[arm][name+'_test_l2'] for arm in ARMS)
                train_rows.append(dict(seed=s, endpoint=name, low_test_relative_l2=lo,
                                       high_test_relative_l2=hi, high_minus_low_pp=100*(hi-lo),
                                       low_round=(r['low']['best_round'] if name == 'best_val' else cfg['n_rounds']),
                                       high_round=(r['high']['best_round'] if name == 'best_val' else cfg['n_rounds'])))
    if probe_rows:
        write_csv(root/'probe_pairs.csv', probe_rows)
        paired_summary(root/'probe_summary.csv', [np.mean([r['high_minus_low'] for r in probe_rows
                                                           if r['seed'] == s]) for s in d['seeds']],
                       'five_step_update_variance')
    if train_rows:
        write_csv(root/'training_pairs.csv', train_rows)
        paired_summary(root/'training_summary.csv', [r['high_minus_low_pp'] for r in train_rows
                                                      if r['endpoint'] == 'best_val'],
                       'best_val_test_error_pp')
    print(root, flush=True)


if __name__ == '__main__':
    main()
