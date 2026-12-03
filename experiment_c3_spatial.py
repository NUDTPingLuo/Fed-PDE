"""Post-process frozen C3 splits and Adam probes with value + spatial-gradient geometry."""
import argparse
import copy
from pathlib import Path

import numpy as np

import experiment_c3 as c3
from geometry_main import ROOT, array_hash, load_json, signature, source_hash, write_csv, write_json
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.partitioning import cluster_solution_responses


def spatial_fields(y, d, window, coords=None):
    """Keep C3's value grid; differentiate only in space, never across time."""
    if d['task'] == 'burgers':
        m = d['base']['output_grid']
        u = np.asarray(y, dtype=float).reshape(len(y), m, m)
        if m < 4 or not np.array_equal(u[:, 0], u[:, -1]):
            raise ValueError('Expected a periodic Burgers grid with a repeated endpoint')
        u = u[:, :, 1:] if window == 'positive_time' else u
        v = u[:, :-1, :]
        dx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) * ((m-1)/2)
        # Restore the repeated endpoint so both channels use the original C3 grid.
        grad = np.concatenate((dx, dx[:, :1]), axis=1)
    else:
        u = np.asarray(y, dtype=float)[:, 0]
        if window != 'all' or coords is None or tuple(map(len, coords)) != u.shape[1:]:
            raise ValueError('Darcy requires two coordinate vectors on the strided pressure grid')
        if any(len(c) < 3 or not np.all(np.diff(c) > 0) for c in coords):
            raise ValueError('Invalid Darcy spatial grid')
        grad = np.stack(np.gradient(u, *coords, axis=(1, 2), edge_order=2), axis=1)
    return u.reshape(len(u), -1), grad.reshape(len(u), -1)


def pair_rms(x):
    """RMS Euclidean distance over distinct unordered sample pairs (no outcomes)."""
    scale = float(np.sqrt(2*np.sum((x-x.mean(axis=0))**2)/(len(x)-1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Cannot scale a non-finite or constant channel')
    return scale


def measure(features, groups, d, pool):
    cost = normalized_input_cost(features)
    book = cluster_solution_responses(features, d['bins'], c3.rng_seed(d,pool,4))
    return [(float(input_profile(cost,g).mean()), c3.bin_stats(book,g)[2]) for g in groups]


def read_probes(src, pool, geo, d):
    ids = [r['id'] for r in geo['rows']]
    expected = [(k, i) for k in range(d['repeats']) for i in ids]
    result = {}
    for init in d['inits']:
        run = c3.artifact(src/f'pool_{pool:02}_init_{init}.json', None, False)
        rr = run['rows']
        if (run['geometry'] != signature(geo) or run['init'] != init or
                [(r['repeat'],r['id']) for r in rr] != expected or
                any((r['pool'],r['init']) != (pool,init) for r in rr)):
            raise ValueError(f'Incomplete or mismatched C3 probe: pool={pool}, init={init}')
        vals = np.array([r['update_variance'] for r in rr]).reshape(d['repeats'],len(ids))
        if not np.isfinite(vals).all() or np.any(vals < 0):
            raise ValueError('Invalid frozen update variance')
        result[init] = vals.mean(axis=0)
    return result


def pool_geometry(pool, f, geo, d):
    _, y = c3.get_data(d, f)  # verifies sample IDs and the input hash
    if array_hash(y) != geo['yhash']:
        raise ValueError('Solution hash differs from C3; use the original dataset/solver environment')
    coords = None
    if d['task'] == 'darcy':
        import h5py
        cfg = d['base']['dataset']
        with h5py.File(cfg['path'],'r') as h:
            coords = tuple(h[key][::cfg['spatial_stride']].astype(float)
                           for key in ('x-coordinate','y-coordinate'))
    groups = [np.asarray(r['groups']) for r in f['rows']]
    rows, scales = [], {}
    for window in (('all','positive_time') if d['task']=='burgers' else ('all',)):
        u, grad = spatial_fields(y,d,window,coords)
        s0,s1 = pair_rms(u),pair_rms(grad)
        scales[window] = dict(value_pair_rms=s0, gradient_pair_rms=s1)
        original = ([(r['full_solution_w1'],r['solution_bin_w1']) for r in geo['rows']]
                    if window=='all' else measure(u,groups,d,pool))
        features = np.concatenate((u/s0,grad/s1),axis=1) / np.sqrt(2)
        combined = measure(features,groups,d,pool)
        for r, (full,bins), (new_full,new_bins) in zip(geo['rows'], original, combined):
            rows.append(dict(pool=pool,window=window,id=r['id'],family=r['family'],
                             input_w1=r['input_w1'], value_full=full,value_bin=bins,
                             spatial_full=new_full,spatial_bin=new_bins))
    return dict(scales=scales,rows=rows)


def evaluate(rows, probes, d):
    by_init, by_pool, summary = [], [], []
    for window in dict.fromkeys(r['window'] for r in rows):
        for pool in range(d['pools']):
            block = [r for r in rows if (r['window'],r['pool'])==(window,pool)]
            for init,values in probes[pool].items():
                for resolution in ('full','bin'):
                    # Reuse C3's exact tie rules, Spearman and conflict denominators.
                    geo = dict(rows=[dict(input_w1=r['input_w1'],solution_bin_w1=r['spatial_'+resolution],
                                          full_solution_w1=r['value_'+resolution]) for r in block])
                    s = c3.rank_metrics(geo, values, d)
                    result = dict(pool=pool,init=init,window=window,resolution=resolution,
                                  rho_input=s['rho_input_w1'],rho_value=s['rho_full_solution_w1'],
                                  rho_spatial=s['rho_solution_bin_w1'])
                    a,b = result['rho_spatial'],result['rho_value']
                    result['delta_rho'] = None if a is None or b is None else a-b
                    for name,key in [('value','full_solution_w1'),('spatial','solution_bin_w1')]:
                        result['accuracy_'+name] = s['accuracy_'+key]
                        for prefix in ('conflict_rate','n_decided','second_win'):
                            result[prefix+'_'+name+'_vs_input'] = s[prefix+'_input_w1_vs_'+key]
                    by_init.append(result)
        for resolution in ('full','bin'):
            cells = [r for r in by_init if (r['window'],r['resolution'])==(window,resolution)]
            keys = [k for k in cells[0] if k not in ('pool','init','window','resolution')
                    and not k.startswith('n_decided')]
            pool_rows = [dict(pool=p,window=window,resolution=resolution,
                              **c3.average_metrics([r for r in cells if r['pool']==p],keys))
                         for p in range(d['pools'])]
            by_pool.extend(pool_rows)
            summary.append(dict(window=window,resolution=resolution,**c3.average_metrics(pool_rows,keys)))
    return by_init,by_pool,summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,choices=['burgers','darcy'])
    parser.add_argument('--c3-dir',type=Path,default=ROOT/'results/experiment_c3')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'results/experiment_c3_spatial')
    parser.add_argument('--data-path',type=Path,help='relocated original Darcy HDF5')
    parser.add_argument('--smoke',action='store_true',help='read existing C3 smoke checkpoints')
    a = parser.parse_args(argv)
    if a.data_path and a.task!='darcy':
        parser.error('--data-path is Darcy-only')
    mode = 'smoke' if a.smoke else 'formal'
    src = (a.c3_dir/mode/a.task).resolve()
    out = (a.output_dir/mode/a.task).resolve()
    if out==src or src in out.parents or a.c3_dir.resolve() in out.parents:
        parser.error('Use an output directory outside the source C3 tree')
    d = load_json(src/'protocol.json')
    if d['task'] != a.task or d['steps']!=5 or d['optimizer']!='adam':
        raise ValueError('Not the expected frozen C3 protocol')
    data = copy.deepcopy(d)
    if a.data_path:
        data['base']['dataset']['path'] = str(a.data_path)
    protocol = dict(c3_protocol=signature(d),method='equal RMS-scaled value and spatial derivative',
                    scale='within-pool RMS over distinct sample pairs',weights=[0.5,0.5],
                    endpoint='original five-step Adam update variance; no retraining',
                    source=source_hash(['experiment_c3_spatial.py','experiment_c3.py','experiment_b.py',
                                        'util/partitioning.py','util/input_matched_geometry.py']))
    meta = out/'protocol.json'
    if meta.exists() and load_json(meta)!=protocol:
        raise ValueError('Protocol/source changed; choose a new --output-dir')
    write_json(meta,protocol)
    rows,probes = [],{}
    for pool in range(d['pools']):
        f = c3.artifact(src/f'pool_{pool:02}_freeze.json', None, False)
        geo = c3.artifact(src/f'pool_{pool:02}_geometry.json', None, False)
        if (f['protocol']!=signature(d) or f['pool']!=pool or geo['freeze']!=signature(f)
                or [r['id'] for r in geo['rows']]!=[r['id'] for r in f['rows']]):
            raise ValueError(f'Frozen C3 geometry mismatch in pool {pool}')
        probes[pool] = read_probes(src,pool,geo,d)
        path = out/f'pool_{pool:02}_geometry.json'
        key = signature([protocol,signature(geo)])
        print(f'{a.task} pool {pool+1}/{d["pools"]}: '+('reuse' if path.exists() else 'measure'),flush=True)
        if path.exists():
            cached = load_json(path)
            if cached['key']!=key:
                raise ValueError('Stale geometry cache; choose a new --output-dir')
        else:
            cached = dict(key=key,**pool_geometry(pool,f,geo,data))
            write_json(path,cached)
        rows.extend(cached['rows'])
    cells,pools,summary = evaluate(rows,probes,d)
    for name,table in [('partition_distances',rows),('by_init',cells),('by_pool',pools),('summary',summary)]:
        write_csv(out/(name+'.csv'),table)
    print(out/'summary.csv',flush=True)


if __name__ == '__main__':
    main()
