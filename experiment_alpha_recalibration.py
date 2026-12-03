"""Geometry-only, nested-grid replication of the prospective bin-control experiment."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from experiment_bin_control import choose, grid, seedof
from experiment import make_task
from geometry_main import (ROOT, SEEDS, array_hash, load_json, plan, signature,
                           source_hash, write_csv, write_json)

COARSE = [10., 1., .1, .01]
DENSE = np.logspace(1, -2, 13).tolist()
DENSE[::4] = COARSE  # exactly identical keys, including on older NumPy versions
GRIDS = {'coarse4': COARSE, 'dense13': DENSE}
TARGETS = [.05, .15, .30]
LEGACY_BLOCK = 160 + 400 + 400 + 100


def darcy_ids(total, i, smoke):
    """Split by record ID using the original bin_control permutation, not a reshuffle."""
    perm = np.random.default_rng(613407).permutation(total)
    n, nr = (48, 32) if smoke else (400, 160)
    end_old = len(SEEDS) * LEGACY_BLOCK
    start = end_old + (len(SEEDS)*800 if smoke else i*800)
    if start + 2*n > total:
        raise ValueError(f'Need at least {start + 2*n} Darcy records, found {total}.')
    return [perm[i*LEGACY_BLOCK:i*LEGACY_BLOCK+nr],
            perm[start:start+n], perm[start+n:start+2*n]]


def load_pools(a, base, i):
    n, nr = (48, 32) if a.smoke else (400, 160)
    if a.task == 'darcy':
        import h5py
        with h5py.File(base['dataset']['path'], 'r') as h:
            ids = darcy_ids(len(h['nu']), i, a.smoke)
            stride = base['dataset']['spatial_stride']
            def read(key, subset):
                ds = h[key]
                order = np.argsort(subset)
                ix = subset[order]
                arr = ds[ix, ::stride, ::stride] if ds.ndim == 3 else ds[ix, -1, ::stride, ::stride]
                return arr[np.argsort(order), None].astype(np.float32)
            return [(read('nu', v), read('tensor', v)) for v in ids], [v.tolist() for v in ids]
    op = make_task(base)
    # Reproduce the reference inputs exactly (some samplers depend on batch length).
    ref = op.sample_conditions(32+48+48+8 if a.smoke else LEGACY_BLOCK, seedof(613407, i))[:nr]
    ns = 2026112801 if a.smoke else 2026112800
    xs = [ref] + [op.sample_conditions(n, seedof(ns, i, tag)) for tag in (1, 2)]
    return [(x, op.solve_batch(x)) for x in xs], None


def freeze(path, content):
    if path.exists():
        if load_json(path) != content:
            raise ValueError(f'Protocol/data mismatch: {path}. Use a new output directory.')
    else:
        write_json(path, content)


def select(d, cal):
    return {name: choose(dict(d, alphas=alphas), cal) for name, alphas in GRIDS.items()}


def score(d, seed, choices, evaluation):
    ix = {(v['method'], v['alpha'], v['rep']): v['excess'] for v in evaluation}
    rows, pools = [], []
    for g, selected in choices.items():
        for method, alphas in selected.items():
            block, levels = [], []
            for target, alpha in zip(d['targets'], alphas):
                vals = []
                for rep in range(d['reps']):
                    val = ix[method, alpha, rep]
                    err = abs(val-target)
                    block.append(dict(seed=seed, grid=g, method=method, target=target, alpha=alpha,
                                      rep=rep, achieved=val, abs_error=err, hit=int(err<=d['tol'])))
                    vals.append(val)
                levels.append(np.mean(vals))
            rows.extend(block)
            pools.append(dict(seed=seed, grid=g, method=method,
                mae=float(np.mean([v['abs_error'] for v in block])),
                hit_rate=float(np.mean([v['hit'] for v in block])),
                ordered=int(np.all(np.diff(levels)>0)), distinct_alpha=len(set(alphas)),
                achieved_span=float(levels[-1]-levels[0])))
    return rows, pools


def summarize(d, pools):
    ix = {(r['grid'],r['method'],r['seed']): r['mae'] for r in pools}
    pairs = [((g,m),(g,'solution')) for g in GRIDS for m in d['methods'] if m!='solution']
    pairs += [(('coarse4',m),('dense13',m)) for m in d['methods']]
    for (g,m),(h,k) in pairs:
        v = np.array([ix[g,m,s]-ix[h,k,s] for s in d['seeds']])
        half = student_t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)) if len(v)>1 else None
        yield dict(first=f'{g}/{m}',second=f'{h}/{k}',n_pools=len(v),
                   mae_first_minus_second=float(v.mean()),positive_pools=int((v>0).sum()),
                   ci95_low=None if half is None else v.mean()-half,
                   ci95_high=None if half is None else v.mean()+half)


def target_summary(d, rows):
    for grid_name in GRIDS:
        for method in d['methods']:
            for target in d['targets']:
                block=[v for v in rows if (v['grid'],v['method'],v['target'])==(grid_name,method,target)]
                achieved=[np.mean([v['achieved'] for v in block if v['seed']==seed]) for seed in d['seeds']]
                yield dict(grid=grid_name,method=method,target=target,n_pools=len(achieved),
                           mean_achieved=np.mean(achieved),mean_bias=np.mean(achieved)-target,
                           mae=np.mean([v['abs_error'] for v in block]),
                           hit_rate=np.mean([v['hit'] for v in block]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,choices=['burgers','darcy'])
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--data-path',type=Path)
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/alpha_recalibration')
    a=p.parse_args()
    if a.data_path and a.task!='darcy': p.error('--data-path is Darcy only')
    a.viscosity,a.device,a.rounds=.005,'cpu',None
    base,_,_,_=plan(a)
    dest=a.output_dir/('smoke' if a.smoke else 'formal')/a.task
    d=dict(task=a.task,base=base,seeds=[42] if a.smoke else list(SEEDS),
           methods=['input','solution']+(['coarse_resistance'] if a.task=='darcy' else []),
           bins=4 if a.smoke else 10,clients=4 if a.smoke else 10,alphas=DENSE,grids=GRIDS,
           targets=TARGETS,tol=.05,reps=2 if a.smoke else 3,n=48 if a.smoke else 400,
           reference=32 if a.smoke else 160,
           primary='paired pool MAE over all targets and allocation repeats',
           source=source_hash(['experiment_alpha_recalibration.py','experiment_bin_control.py',
                   'geometry_main.py','util/input_matched_geometry.py','util/partitioning.py','operator_tasks/tasks.py']))
    freeze(dest/'protocol.json',d)
    rows,pools=[],[]
    for i,seed in enumerate(d['seeds']):
        print(f'{a.task} seed={seed}: preparing fixed reference and new pools',flush=True)
        (ref,cal,ev),ids=load_pools(a,base,i)
        identity=dict(protocol=signature(d),seed=seed,ids=ids,
                      hashes=[[array_hash(c) for c in pool] for pool in [ref,cal,ev]])
        devpath=dest/f'seed_{seed}_calibration.json'
        evpath=dest/f'seed_{seed}_evaluation.json'
        if not devpath.exists():
            print('  scanning calibration grid and freezing both selections',flush=True)
            dev,_=grid(d,1,cal,ref,seed)
            write_json(devpath,dict(identity=identity,scan=dev,choices=select(d,dev)))
        saved=load_json(devpath)
        if saved['identity']!=identity or saved['choices']!=select(d,saved['scan']):
            raise ValueError(f'Invalid calibration artifact: {devpath}')
        if not evpath.exists():
            print('  evaluating shared grid, without reselecting alpha',flush=True)
            scores,_=grid(d,2,ev,ref,seed)
            write_json(evpath,dict(identity_hash=signature(identity),scan=scores,digest=signature(scores)))
        result=load_json(evpath)
        if result['identity_hash']!=signature(identity) or result['digest']!=signature(result['scan']):
            raise ValueError(f'Invalid evaluation artifact: {evpath}')
        rr,pp=score(d,seed,saved['choices'],result['scan'])
        rows.extend(rr);pools.extend(pp)
    write_csv(dest/'by_target_raw.csv',rows)
    write_csv(dest/'by_target.csv',list(target_summary(d,rows)))
    write_csv(dest/'by_pool.csv',pools)
    write_csv(dest/'paired_summary.csv',list(summarize(d,pools)))
    print(dest/'paired_summary.csv',flush=True)


if __name__=='__main__':
    main()
