"""Reference-only response summaries and reconstruction of Fig. 2 allocations."""
from types import SimpleNamespace

import numpy as np

import experiment_alpha_recalibration as cal
from experiment_bin_control import allocate, feature, predict_bins, seedof
from geometry_main import array_hash, load_json, signature
from util.input_matched_geometry import input_profile, normalized_input_cost

SIMPLE = ('mean', 'energy', 'mean_energy', 'pca5', 'random_bins')
MAIN = ('input', 'solution')
NS = 613409


def summary_features(method, reference, values):
    r, v = [np.asarray(a, dtype=float).reshape(len(a), -1) for a in (reference, values)]
    if method == 'pca5':
        centre = r.mean(0)
        r = r-centre
        # Thin PCA in sample space, unwhitened, with no validation/evaluation fit.
        eig, u = np.linalg.eigh(r @ r.T)
        keep = np.flatnonzero(eig > eig[-1]*1e-12)[-5:]
        if not len(keep):
            raise ValueError('No nonzero reference principal components')
        basis = (u[:,keep].T @ r)/np.sqrt(eig[keep,None])
        return r @ basis.T, (v-centre) @ basis.T
    cols = {'mean':[0], 'energy':[1], 'mean_energy':[0,1]}[method]
    def stats(a):
        return np.stack([a.mean(1), (a*a).mean(1)], 1)[:,cols]
    ref = stats(r)
    centre, scale = ref.mean(0), np.maximum(ref.std(0), 1e-14)
    return (ref-centre)/scale, (stats(v)-centre)/scale


def labels_for(ref, pool, methods, bins, seed, split):
    labels = {}
    for method in methods:
        if method == 'random_bins':
            # Preserve solution-bin counts, break sample identity independently per pool.
            rng = np.random.default_rng(seedof(NS,seed,split,10))
            labels[method] = rng.permutation(labels['solution'])
            continue
        if method in SIMPLE:
            a, b = summary_features(method, ref[1], pool[1])
        else:
            a, b = [feature(method, *z) for z in (ref, pool)]
        labels[method] = predict_bins(a, b, bins, seed)
    return labels


def load_fig2(root, task, seed):
    folder = root/'alpha_recalibration'/'formal'/task
    d = load_json(folder/'protocol.json')
    if d['task'] != task or d['grids'] != cal.GRIDS or d['seeds'] != list(cal.SEEDS):
        raise ValueError('Expected formal Fig. 2 protocol')
    i = d['seeds'].index(seed)
    pools, ids = cal.load_pools(SimpleNamespace(task=task, smoke=False), d['base'], i)
    dev = load_json(folder/f'seed_{seed}_calibration.json')
    ev = load_json(folder/f'seed_{seed}_evaluation.json')
    identity = dict(protocol=signature(d), seed=seed, ids=ids,
                    hashes=[[array_hash(v) for v in pair] for pair in pools])
    if (dev['identity'] != identity or ev['identity_hash'] != signature(identity)
            or ev['digest'] != signature(ev['scan']) or dev['choices'] != cal.select(d,dev['scan'])):
        raise ValueError(f'Fig. 2 source/pool mismatch: {folder} seed {seed}')
    return d, pools, dev, ev


def holdout_ids(total, i, used):
    # Old bin_control occupied [0,5300), new Fig. 2 cal/eval [5300,9300).
    start = len(cal.SEEDS)*(cal.LEGACY_BLOCK+800) + 140*i
    if total < len(cal.SEEDS)*(cal.LEGACY_BLOCK+940):
        raise ValueError('Need 140 additional Darcy examples per pool')
    v = np.random.default_rng(613407).permutation(total)[start:start+140]
    if np.intersect1d(v, np.asarray(sum(used, []))).size:
        raise ValueError('Darcy holdout overlap')
    return [v[:40].tolist(), v[40:].tolist()]


def holdouts(d, seed, used):
    i = d['seeds'].index(seed)
    if d['task'] == 'burgers':
        op = cal.make_task(d['base'])
        def make(n, role):
            x = op.sample_conditions(n, seedof(NS, seed, role))
            return x, op.solve_batch(x)
        return make(40,3), make(100,4), None
    import h5py
    cfg = d['base']['dataset']
    with h5py.File(cfg['path'], 'r') as h:
        ids = holdout_ids(len(h['nu']), i, used)
        def read(key, rows):
            ds, s = h[key], cfg['spatial_stride']
            idx = np.sort(rows)
            x = ds[idx,::s,::s] if ds.ndim == 3 else ds[idx,-1,::s,::s]
            return x[:,None].astype(np.float32)
        return (*[(read('nu',r),read('tensor',r)) for r in ids], [sorted(r) for r in ids])


def reconstruct(d, pools, dev, ev):
    ref, calibration, evaluation = pools
    seed = dev['identity']['seed']
    extended = dict(d, methods=d['methods']+list(SIMPLE))
    def scan(split, pool, archived, selected=None):
        labels = labels_for(ref, pool, extended['methods'], d['bins'], seed, split)
        xc, yc = map(normalized_input_cost, pool)
        rows, assignments = [], {}
        known = {(r['method'], r['alpha'], r['rep']):r for r in archived}
        for rep in range(d['reps']):
            common = seedof(seed,split,rep,290)
            def add(method, alpha, g, baseline=None):
                xw, yw = [float(input_profile(cost,g).mean()) for cost in (xc,yc)]
                key = (method,alpha,rep)
                if method not in SIMPLE:
                    r = known[key]
                    if not np.allclose([xw,yw],[r['xw'],r['yw']], atol=1e-9,rtol=1e-9):
                        raise ValueError(f'Fig. 2 reconstruction failed: {key}')
                row = dict(method=method,alpha=alpha,rep=rep,xw=xw,yw=yw,
                           excess=0. if baseline is None else yw-baseline)
                rows.append(row)
                if selected is not None and (method=='random' or alpha in selected['dense13'][method]):
                    assignments[key] = g
                return yw
            null = add('random',0.,allocate(labels['solution'], d['clients'],d['bins'],None,common))
            for method, ids in labels.items():
                for alpha in d['alphas']:
                    if selected is not None and not any(alpha in s[method] for s in selected.values()):
                        continue
                    add(method,alpha,allocate(ids,d['clients'],d['bins'],alpha,common),null)
        return rows, assignments, labels
    before, _, _ = scan(1,calibration,dev['scan'])
    choices = cal.select(extended,before)
    for grid, original in dev['choices'].items():
        if any(choices[grid][m] != a for m,a in original.items()):
            raise ValueError('Recomputed Fig. 2 choice differs')
    after, groups, labels = scan(2,evaluation,ev['scan'],choices)
    rows, summary = cal.score(extended,seed,choices,after)
    index = {(r['method'],r['alpha'],r['rep']):r for r in after}
    arms = []
    for key,g in groups.items():
        method,alpha,rep = key
        targets = [] if method=='random' else [t for t,a in zip(d['targets'],choices['dense13'][method]) if alpha==a]
        arms.append(dict(index[key],targets=targets,allocation=array_hash(g),groups=g.tolist()))
    return dict(identity=dev['identity'], choices=choices, calibration=before,
                labels={k:v.tolist() for k,v in labels.items()}, arms=arms,
                scores=rows, pool_scores=summary)
