"""C3: do input and response distances rank dispersion after five local Adam steps?"""
import argparse
import copy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr

from experiment import make_task, model_spec
from experiment_b import FAMILIES, assignments, bands, bin_stats, normalize, rng_seed
from experiment_c1 import artifact
from geometry_main import (ROOT, array_hash, load_json, make_initialized_model, plan,
                           signature, source_hash, write_csv, write_json)
from real_world.datasets import _chosen_indices
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.partitioning import cluster_solution_responses


DISTANCES = ('input_w1', 'solution_bin_w1', 'full_solution_w1')


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['burgers','darcy'], required=True)
    p.add_argument('--stage', choices=['partition','probe','evaluate','all'], default='all')
    p.add_argument('--device', default='auto')
    p.add_argument('--data-path', type=Path, help='override Darcy HDF5 location')
    p.add_argument('--output-dir', type=Path, default=ROOT/'results/experiment_c3')
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args(argv)
    if a.task == 'burgers' and a.data_path:
        p.error('--data-path applies only to Darcy')
    return a


def design(a):
    args = SimpleNamespace(**vars(a), viscosity=.005, rounds=None)
    base, _, sizes, _ = plan(args)
    # Reserve cases from both the original public benchmark and B's formal protocol.
    reserve = {}
    if a.task == 'darcy':
        full, _, _, _ = plan(SimpleNamespace(**{**vars(args), 'smoke':False}))
        cfg = full['dataset']
        reserve = dict(public_n=cfg['n_train']+cfg['n_test'], public_seed=cfg['split_seed'],
                       b_n=4000, b_seed=194027)
    return dict(version=1, task=a.task, base=base, root_seed=804733 if not a.smoke else 804734,
                pools=5 if not a.smoke else 2, n=(800 if a.task=='burgers' else 400) if not a.smoke else 48,
                bins=sizes[3], clients=sizes[2], per_family=8 if not a.smoke else 2,
                families=list(FAMILIES), inits=[173,797,1741] if not a.smoke else [173,797],
                repeats=3 if not a.smoke else 2, optimizer='adam', lr=.001, steps=5,
                batch=16 if not a.smoke else 4, reserve=reserve, distance_atol=1e-4,
                update_rtol=1e-6, source=source_hash([
                    'experiment_c3.py','experiment_c1.py','experiment_b.py','geometry_main.py',
                    'experiment.py','operator_tasks/tasks.py','real_world/models.py','real_world/training.py',
                    'real_world/datasets.py','util/torch_training.py','util/input_matched_geometry.py',
                    'util/matched_geometry.py','util/partitioning.py']))


def darcy_ids(total,d,pool):
    r = d['reserve']
    b = np.random.default_rng(r['b_seed']).permutation(total)[:r['b_n']]
    public = _chosen_indices(total, r['public_n'], 0, r['public_seed'])
    unused = np.setdiff1d(np.arange(total), np.union1d(b,public))
    if len(unused) < d['pools']*d['n']:
        raise ValueError('Not enough fresh Darcy cases after excluding prior B and public splits')
    order = np.random.default_rng(d['root_seed']).permutation(unused)
    return np.sort(order[pool*d['n']:(pool+1)*d['n']])


def field(d,pool,target=False,x=None):
    if d['task']=='burgers':
        op = make_task(d['base'])
        return op.solve_batch(x) if target else (op.sample_conditions(d['n'],rng_seed(d,pool,1)),[])
    import h5py
    cfg = d['base']['dataset']
    with h5py.File(cfg['path'],'r') as f:
        total = len(f['nu'])
        ids = darcy_ids(total,d,pool)
        ds = f['tensor' if target else 'nu']
        s = cfg['spatial_stride']
        if len(ds)!=total:
            raise ValueError('Darcy X and y counts differ')
        if ds.ndim==3:
            v = ds[ids,::s,::s]
        elif ds.ndim==4 and (target or ds.shape[1]==1):
            v = ds[ids,-1,::s,::s]
        else:
            raise ValueError(f'Unexpected Darcy shape {ds.shape}')
    v = np.asarray(v,dtype=np.float32)[:,None]
    return v if target else (v,ids.tolist())


def freeze(d,pool):
    x,ids = field(d,pool)
    cost = normalized_input_cost(x)
    rows = []
    for fam,rep,g in assignments(x,*bands(x),d,pool):
        rows.append(dict(id=len(rows), family=fam, member=rep, groups=g.tolist(),
                         input_w1=float(input_profile(cost,g).mean())))
    return dict(protocol=signature(d),pool=pool,source_ids=ids,xhash=array_hash(x),rows=rows)


def get_data(d,f):
    x,ids = field(d,f['pool'])
    if ids!=f['source_ids'] or array_hash(x)!=f['xhash']:
        raise ValueError('Inputs no longer match frozen partition')
    return x,field(d,f['pool'],True,x)


def geometry(d,f,y):
    # Measures for ALL frozen partitions; no outcome-based selection of pairs.
    book = cluster_solution_responses(y.reshape(len(y),-1),d['bins'],rng_seed(d,f['pool'],4))
    cost = normalized_input_cost(y)
    rows = []
    for r in f['rows']:
        g = np.asarray(r['groups'])
        rows.append(dict(**{k:v for k,v in r.items() if k!='groups'},
                         solution_bin_w1=bin_stats(book,g)[2],
                         full_solution_w1=float(input_profile(cost,g).mean())))
    return dict(freeze=signature(f),yhash=array_hash(y),rows=rows)


def batch_schedule(d,pool,repeat):
    from real_world.training import _batch_indices
    rng = np.random.RandomState(rng_seed(d,pool,100+repeat))
    return np.array([list(_batch_indices(d['n']//d['clients'],d['batch'],d['steps'],rng))
                     for _ in range(d['clients'])])


def vector(model):
    """Real Euclidean coordinates, including both parts of complex FNO weights."""
    import torch
    parts = []
    for p in model.parameters():
        v = p.detach()
        parts.append((torch.view_as_real(v.resolve_conj()) if v.is_complex() else v).reshape(-1))
    return torch.cat(parts).double()


def one_partition(worker,broadcast,initial,x,y,groups,schedule,d):
    import torch
    from real_world.training import _optimizer
    mean = torch.zeros_like(initial)
    m2 = initial.new_zeros(())
    mass = 0
    for indices,draws in zip(groups,schedule):
        worker.load_state_dict(broadcast)
        worker.train()
        opt = _optimizer(worker,d)  # empty Adam moments for each client/broadcast
        for idx in indices[draws]:
            b = torch.as_tensor(idx,device=x.device)
            opt.zero_grad(set_to_none=True)
            (worker(x[b])-y[b]).square().mean().backward()
            opt.step()
        delta = vector(worker)-initial
        # Weighted online sum of squared deviations, without storing K vectors.
        n = len(indices)
        diff = delta-mean
        m2 += (mass*n/(mass+n))*diff.square().sum()
        mean += (n/(mass+n))*diff
        mass += n
    var = float(m2/mass)
    mean_sq = float(mean.square().sum())
    if not np.isfinite(var+mean_sq):
        raise ValueError('Nonfinite local Adam update')
    return dict(update_variance=var, mean_update_sq=mean_sq, update_energy=var+mean_sq)


def tensors(d,x,y,device):
    import torch
    if d['task']=='darcy':
        x,y = normalize(x),normalize(y)
    return tuple(torch.as_tensor(v,dtype=torch.float32,device=device) for v in (x,y))


def probe(d,f,geo,init,x,y):
    model_data = dict(train_x=x, train_y=y)
    if d['task']=='burgers':
        model_data['spec'] = model_spec(d['base'],make_task(d['base']))
    worker = make_initialized_model(SimpleNamespace(task=d['task']),d['base'],model_data,init).to(x.device)
    broadcast = copy.deepcopy(worker.state_dict())
    initial = vector(worker)
    model_hash = signature({k:array_hash(v.cpu().numpy()) for k,v in broadcast.items()})
    pool = f['pool']
    rows = []
    for rep in range(d['repeats']):
        schedule = batch_schedule(d,pool,rep)
        for r in f['rows']:
            v = one_partition(worker,broadcast,initial,x,y,np.asarray(r['groups']),schedule,d)
            rows.append(dict(pool=pool,init=init,repeat=rep,id=r['id'],**v))
            if (r['id']+1)%8==0:
                print(f"pool={pool} init={init} repeat={rep+1}/{d['repeats']} splits={r['id']+1}/{len(f['rows'])}",flush=True)
    return dict(geometry=signature(geo),init=init,device=str(x.device),model_hash=model_hash,rows=rows)


def rank_metrics(geo,values,d):
    # Compare two partitions within a pool and a single broadcast initialization.
    i,j = np.triu_indices(len(values),1)
    v = np.asarray(values)
    def sign(a,tol):
        diff = a[i]-a[j]
        return np.where(abs(diff)<=tol,0,np.sign(diff))
    u = sign(v,d['update_rtol']*np.maximum(abs(v[i]),abs(v[j])))
    def rate(a,b):
        return float(a/b) if b else None
    result = dict(n_pairs=len(u))
    signs = {}
    for key in DISTANCES:
        a = np.array([r[key] for r in geo['rows']])
        z = signs[key] = sign(a,d['distance_atol'])
        keep = (u!=0)&(z!=0)
        result['rho_'+key] = float(spearmanr(a,v)[0]) if np.ptp(a) and np.ptp(v) else None
        result['n_resolved_'+key] = int(keep.sum())
        result['accuracy_'+key] = rate(((z==u)&keep).sum(),keep.sum())
    for a,b in combinations(DISTANCES,2):
        za,zb = signs[a],signs[b]
        keep = (za!=0)&(zb!=0)
        conflict = keep&(za!=zb)
        resolved = conflict&(u!=0)
        agreed = keep&(za==zb)&(u!=0)
        agreed = keep&(za==zb)&(u!=0)
        name = a+'_vs_'+b
        result['n_conflict_'+name] = int(conflict.sum())
        result['n_decided_'+name] = int(resolved.sum())
        result['conflict_rate_'+name] = rate(conflict.sum(),keep.sum())
        result['second_win_'+name] = rate(((zb==u)&resolved).sum(),resolved.sum())
        result['n_agree_decided_'+name] = int(agreed.sum())
        result['agree_correct_'+name] = rate(((za==u)&agreed).sum(),agreed.sum())
        result['n_agree_decided_'+name] = int(agreed.sum())
        result['agree_correct_'+name] = rate(((za==u)&agreed).sum(),agreed.sum())
    return result


def average_metrics(rows, keys):
    result = {}
    for key in keys:
        vals = [r[key] for r in rows if r[key] is not None]
        result[key] = float(np.mean(vals)) if vals else None
        result['n_valid_'+key] = len(vals)
    return result


def evaluate(d,out,geos,chunks):
    raw,parts,by_init,by_pool = [],[],[],[]
    states = {}
    for pool,geo in enumerate(geos):
        block = []
        for init in d['inits']:
            run = chunks[pool,init]
            if states.setdefault(init,run['model_hash'])!=run['model_hash']:
                raise ValueError('Broadcast initialization differs across pools')
            raw.extend(run['rows'])
            values = []
            for r in geo['rows']:
                reps = [s['update_variance'] for s in run['rows'] if s['id']==r['id']]
                values.append(float(np.mean(reps)))
                parts.append(dict(pool=pool,init=init,**r,update_variance_mean=values[-1],
                                  update_variance_sd=float(np.std(reps,ddof=1))))
            stats = rank_metrics(geo,values,d)
            block.append(dict(pool=pool,init=init,**stats))
        by_init.extend(block)
        keys = [k for k in stats if not k.startswith('n_')]
        by_pool.append(dict(pool=pool,**average_metrics(block,keys)))
    write_csv(out/'repeat_raw.csv',raw)
    write_csv(out/'partitions.csv',parts)
    write_csv(out/'by_init.csv',by_init)
    write_csv(out/'by_pool.csv',by_pool)
    write_json(out/'summary.json',dict(endpoint='sample-weighted variance of five-step Adam increments',
                                       pools=len(by_pool),**average_metrics(by_pool,keys)))
    print(f"Summary: {out/'summary.json'}",flush=True)


def main(argv=None):
    a = cli(argv)
    d = design(a)
    out = a.output_dir/('smoke' if a.smoke else 'formal')/a.task
    meta = out/'protocol.json'
    if meta.exists():
        if signature(load_json(meta))!=signature(d):
            raise ValueError('Protocol/source has changed; use a fresh --output-dir')
    elif a.stage in ('all','partition'):
        write_json(meta,d)
    else:
        raise ValueError('Run --stage partition first')
    frozen,geos,chunks = [],[],{}
    for pool in range(d['pools']):
        print(f"Checking input-only partitions, pool {pool}",flush=True)
        f = artifact(out/f'pool_{pool:02}_freeze.json',lambda:freeze(d,pool),a.stage in ('all','partition'))
        if f['protocol']!=signature(d) or f['pool']!=pool:
            raise ValueError('Incompatible frozen pool')
        frozen.append(f)
    if a.stage=='partition':
        return
    for pool,f in enumerate(frozen):
        path = out/f'pool_{pool:02}_geometry.json'
        runpath = lambda seed: out/f'pool_{pool:02}_init_{seed}.json'
        fresh = a.stage!='evaluate' and (not path.exists() or any(not runpath(i).exists() for i in d['inits']))
        if fresh:
            print(f'Loading frozen pool {pool}, measuring response geometry / updates',flush=True)
            x,y = get_data(d,f)
        geo = artifact(path,lambda:geometry(d,f,y),fresh)
        if geo['freeze']!=signature(f) or (fresh and geo['yhash']!=array_hash(y)):
            raise ValueError('Incompatible response geometry')
        geos.append(geo)
        if fresh:
            from real_world.training import resolve_device
            tx,ty = tensors(d,x,y,resolve_device(a.device))
        for init in d['inits']:
            run = artifact(runpath(init),lambda:probe(d,f,geo,init,tx,ty),fresh)
            if (run['geometry']!=signature(geo) or run['init']!=init or
                [(r['pool'],r['init'],r['repeat'],r['id']) for r in run['rows']] !=
                [(pool,init,k,r['id']) for k in range(d['repeats']) for r in geo['rows']]):
                raise ValueError('Incomplete or mismatched probe checkpoint')
            chunks[pool,init] = run
        if fresh:
            del tx,ty,x,y
    if a.stage in ('all','evaluate'):
        evaluate(d,out,geos,chunks)


if __name__=='__main__':
    main()
