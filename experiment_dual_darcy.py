"""Controlled two-input Darcy experiment: input scale shift x response-family shift."""
import argparse
import os
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.stats import t as student_t

from geometry_main import ROOT, array_hash, load_json, signature, source_hash, write_csv, write_json
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.partitioning import cluster_solution_responses, client_bin_count_matrix, mean_pairwise_transport


ARMS = 'ABCD'
METRICS = ('raw_input_w1', 'canonical_input_w1', 'pressure_w1', 'pressure_bin_w1')


def solve(a, f):
    """-div(a grad p)=f on the unit square; zero Dirichlet boundary.

    Five-point conservative stencil on interior nodes; harmonic face conductivities.
    """
    n = len(a)
    if a.shape != (n,n) or f.shape != a.shape or np.min(a)<=0 or n<4:
        raise ValueError('Expected positive square permeability on the source grid')
    v = a[1:-1,1:-1]
    idx = np.arange(v.size).reshape(v.shape)
    diag = np.zeros_like(v, dtype=float)
    rr, cc, vv = [], [], []
    for neighbor,sl,other in [
        (a[:-2,1:-1],np.s_[1:,:],np.s_[:-1,:]), (a[2:,1:-1],np.s_[:-1,:],np.s_[1:,:]),
        (a[1:-1,:-2],np.s_[:,1:],np.s_[:,:-1]), (a[1:-1,2:],np.s_[:,:-1],np.s_[:,1:])]:
        face = 2*v*neighbor/(v+neighbor)
        diag += face
        rr.extend(idx[sl].ravel()); cc.extend(idx[other].ravel()); vv.extend(-face[sl].ravel())
    rr.extend(idx.ravel()); cc.extend(idx.ravel()); vv.extend(diag.ravel())
    mat = coo_matrix((vv,(rr,cc)),shape=(v.size,v.size)).tocsr()
    p = np.zeros_like(a,dtype=float)
    p[1:-1,1:-1] = spsolve(mat,f[1:-1,1:-1].ravel()/(n-1)**2).reshape(v.shape)
    if not np.isfinite(p).all():
        raise ValueError('Nonfinite pressure')
    return p


def base_fields(rng,n,family,families):
    x,y = np.meshgrid(np.linspace(0,1,n),np.linspace(0,1,n),indexing='ij')
    modes = np.array([np.cos(np.pi*x),np.cos(np.pi*y),np.sin(2*np.pi*x)*np.sin(np.pi*y),
                      np.sin(np.pi*x)*np.cos(2*np.pi*y)])
    a = np.exp(rng.uniform(-.3,.3)+np.einsum('i,ijk->jk',rng.uniform(-.55,.55,4),modes))
    theta = 2*np.pi*family/families
    cx,cy = .5+.25*np.array([np.cos(theta),np.sin(theta)])+rng.uniform(-.035,.035,2)
    f = .1+rng.uniform(.85,1.15)*np.exp(-((x-cx)**2+(y-cy)**2)/(2*rng.uniform(.09,.14)**2))
    # Fixed independent spatial perturbation, with the same discrete L2 norm as f.
    r = np.sin(np.pi*x)*np.sin(2*np.pi*y)
    return a,f,r*(np.linalg.norm(f)/np.linalg.norm(r))


def configuration(smoke,rounds):
    return dict(version=1,seeds=[42] if smoke else [0,1,42,999,2026],
                families=2 if smoke else 5,per_family=8 if smoke else 40,
                test_per_family=2 if smoke else 10,grid=10 if smoke else 32,
                bins=2 if smoke else 10,scales=[.5,2.],epsilon=[0.,.05,.2],
                model=dict(type='fno2d',width=4 if smoke else 32,modes=3 if smoke else 12,
                           layers=1 if smoke else 4),optimizer='adam',lr=.001,min_lr=.0001,
                lr_schedule='cosine',local_steps=5,batch_size=4 if smoke else 16,
                n_rounds=rounds if rounds is not None else (2 if smoke else 1000),
                source=source_hash(['experiment_dual_darcy.py','experiment_c3.py','real_world/models.py',
                                    'real_world/training.py','util/partitioning.py','util/schedules.py',
                                    'util/input_matched_geometry.py']))


def dataset(d,seed,split):
    rng=np.random.default_rng(np.random.SeedSequence([seed,38177,split]))
    nf=d['families']; m=d['test_per_family'] if split else d['per_family']
    X,Y,near=[],[],[]
    for family in range(nf):
        for _ in range(m):
            a,f,r=base_fields(rng,d['grid'],family,nf)
            p=solve(a,f)
            for c in d['scales']:
                X.append(np.stack((c*a,c*f))); pc=solve(c*a,c*f); Y.append(pc[None])
                if np.linalg.norm(pc-p)>1e-10*np.linalg.norm(p):
                    raise ValueError('Exact scale invariance check failed')
            if split:
                # On held-out groups only: perturb the high-scale copy, compare with p.
                c=d['scales'][-1]
                near.append(np.stack([pc if e==0 else solve(c*a,c*f+e*r) for e in d['epsilon']]))
    return np.stack(X),np.stack(Y),np.asarray(near)


def allocations(d,seed):
    """Each matched pair of clients shares base IDs, never variant IDs."""
    rng=np.random.default_rng(np.random.SeedSequence([seed,9271]))
    nf,m=d['families'],d['per_family']
    if m%(2*nf):
        raise ValueError('Need an even number per family per balanced cohort')
    blocks=np.array([rng.permutation(np.arange(j*m,(j+1)*m)) for j in range(nf)])
    arms={k:[] for k in ARMS}
    for j in range(nf):
        for balanced,skew,parts in [
                ('A','B',[a[j*m//nf:(j+1)*m//nf] for a in blocks]),
                ('C','D',[blocks[j]])]:
            base=np.concatenate(parts)
            switch=np.concatenate([rng.permutation(len(b))%2 for b in parts])
            order=rng.permutation(len(base))
            for side in (0,1):
                arms[balanced].append((2*base+(switch^side))[order])
                arms[skew].append((2*base+side)[order])
    groups={k:np.array(v) for k,v in arms.items()}
    for g in groups.values():
        if not np.array_equal(np.sort(g.ravel()),np.arange(2*nf*m)):
            raise ValueError('Partition omitted or reused a variant')
    return groups


def canonical(x):
    return x / x[:,0:1].mean(axis=(2,3),keepdims=True)


def nearest(book,train,y):
    center=train.reshape(len(train),-1).mean(axis=0)
    vals=(y.reshape(len(y),-1)-center)/book.response_normalizer
    return ((vals[:,None,:]-book.centroids[None,:,:])**2).sum(axis=2).argmin(axis=1)


def audit(d,seed,arrays,near):
    x,y,tx,ty=(arrays[k] for k in ('x','y','tx','ty'))
    # Normalize channel units globally, never separately per client (raw keeps scale).
    costs=[]
    for inp in (x,canonical(x)):
        costs.append(normalized_input_cost(inp/inp.std(axis=(0,2,3),keepdims=True)))
    costs.append(normalized_input_cost(y))
    book=cluster_solution_responses(y.reshape(len(y),-1),d['bins'],seed)
    rows=[]; counts={}
    for arm in ARMS:
        g=arrays[arm]
        cnt=client_bin_count_matrix(book.labels,g,d['bins'])
        vals=[float(input_profile(cost,g).mean()) for cost in costs]
        vals.append(mean_pairwise_transport(cnt/cnt.sum(1,keepdims=True),book.response_cost))
        rows.append(dict(seed=seed,arm=arm,**dict(zip(METRICS,vals))))
        counts[arm]=dict(bin_counts=cnt.tolist(),scale_high_counts=(g%2).sum(1).tolist(),
                         family_counts=[np.bincount(ids//(2*d['per_family']),minlength=d['families']).tolist()
                                        for ids in g])
    base=ty[::2,0]; ref=nearest(book,y,base)
    checks=[]
    for i,eps in enumerate(d['epsilon']):
        v=near[:,i]
        rel=np.linalg.norm((v-base).reshape(len(v),-1),axis=1)/np.linalg.norm(base.reshape(len(v),-1),axis=1)
        checks.append(dict(seed=seed,epsilon=eps,mean_relative_pressure_change=float(rel.mean()),
                           max_relative_pressure_change=float(rel.max()),
                           bin_change_rate=float(np.mean(nearest(book,y,v)!=ref)),
                           n_test_base=len(base)))
    return dict(metrics=rows,counts=counts,equivalence=checks)


def freeze(d,seed,path,enabled):
    meta=path/'frozen.json'; npz=path/'fields.npz'
    if not meta.exists():
        if not enabled:
            raise FileNotFoundError(f'Run --stage geometry first: {meta}')
        x,y,_=dataset(d,seed,0); tx,ty,near=dataset(d,seed,1)
        arrays=dict(x=x,y=y,tx=tx,ty=ty,**allocations(d,seed))
        record=audit(d,seed,arrays,near)
        path.mkdir(parents=True,exist_ok=True)
        tmp=path/'fields.tmp.npz'; np.savez_compressed(tmp,**arrays); os.replace(tmp,npz)
        write_json(meta,dict(protocol=signature(d),seed=seed,hashes={k:array_hash(v) for k,v in arrays.items()},
                             **record))
    record=load_json(meta)
    if record['protocol']!=signature(d) or record['seed']!=seed:
        raise ValueError('Incompatible frozen design')
    with np.load(npz,allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    if {k:array_hash(v) for k,v in arrays.items()}!=record['hashes']:
        raise ValueError(f'Invalid frozen arrays at {path}')
    return record,arrays


def normalized(arrays):
    x,y,tx,ty=(arrays[k] for k in ('x','y','tx','ty'))
    def scale(v,test):
        mean=v.mean(axis=(0,2,3),keepdims=True); std=v.std(axis=(0,2,3),keepdims=True)
        return ((v-mean)/std).astype('float32'),((test-mean)/std).astype('float32'),mean,std
    x,tx,_,_=scale(x,tx); y,ty,mean,std=scale(y,ty)
    return x,y,tx,ty,float(mean.item()),float(std.item())


def observe(stage,cfg,seed,groups,data):
    import torch
    from real_world import training as tr
    x,y,tx,ty,mean,std=data
    if stage=='train':
        state=tr.fedavg_train([x[g] for g in groups],[y[g] for g in groups],cfg,seed)
        return dict(test_relative_l2=tr.relative_error(state,tx,ty,cfg,mean,std,seed))
    from experiment_c3 import one_partition,vector
    device=tr.resolve_device(cfg['device'])
    worker=tr._model(cfg,x,y,seed,device)
    sched=np.array([list(tr._batch_indices(len(g),cfg['batch_size'],cfg['local_steps'],
                          np.random.RandomState(seed+1009*(i+1)))) for i,g in enumerate(groups)])
    return one_partition(worker,tr._state(worker),vector(worker),torch.as_tensor(x,device=device),
                         torch.as_tensor(y,device=device),groups,sched,cfg)


def contrasts(rows,keys):
    pairs=[('B','A'),('C','A'),('D','C'),('D','B'),('B','C')]
    out=[]
    for s in sorted({r['seed'] for r in rows}):
        by={r['arm']:r for r in rows if r['seed']==s}
        for a,b in pairs:
            out.append(dict(seed=s,contrast=a+'-'+b,**{k:by[a][k]-by[b][k] for k in keys}))
    return out


def summarize(paired,keys):
    """Paired descriptive intervals across seed blocks, not clients or variants."""
    result=[]
    for contrast in dict.fromkeys(r['contrast'] for r in paired):
        block=[r for r in paired if r['contrast']==contrast]
        for key in keys:
            val=np.array([r[key] for r in block])
            mu=float(val.mean())
            half=(float(student_t.ppf(.975,len(val)-1)*val.std(ddof=1)/np.sqrt(len(val)))
                  if len(val)>1 else None)
            result.append(dict(contrast=contrast,metric=key,n_seed=len(val),mean_difference=mu,
                               positive_seeds=int((val>0).sum()),
                               ci95_low=None if half is None else mu-half,
                               ci95_high=None if half is None else mu+half))
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['geometry','probe','train','all'],default='geometry')
    p.add_argument('--device',default='auto')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/dual_input_darcy')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--rounds',type=int,help='override training budget; use a separate output root')
    a=p.parse_args(argv)
    if a.rounds is not None and a.rounds<1:
        p.error('--rounds must be positive')
    d=configuration(a.smoke,a.rounds)
    root=a.output_dir/('smoke' if a.smoke else 'formal'); meta=root/'protocol.json'
    if meta.exists() and load_json(meta)!=d:
        raise ValueError('Different configuration/source: choose another --output-dir')
    if not meta.exists() and a.stage not in ('geometry','all'):
        raise FileNotFoundError('Run --stage geometry first using the same configuration')
    write_json(meta,d)
    stages=['geometry','probe','train'] if a.stage=='all' else [a.stage]
    for stage in stages:
        rows=[]; checks=[]
        for seed in d['seeds']:
            folder=root/f'seed_{seed}'
            print(f'{stage} seed={seed}',flush=True)
            rec,arrays=freeze(d,seed,folder,stage=='geometry')
            if stage=='geometry':
                rows.extend(rec['metrics']); checks.extend(rec['equivalence']); continue
            data=normalized(arrays); cfg=dict(d,device=a.device)
            for arm in ARMS:
                path=folder/f'{stage}_{arm}.json'; key=signature([rec['protocol'],rec['hashes'],stage,seed,arm])
                print(f'  {arm}: '+('reuse' if path.exists() else 'run'),flush=True)
                if not path.exists():
                    result=observe(stage,cfg,seed,arrays[arm],data)
                    if not all(np.isfinite(v) for v in result.values()):
                        raise ValueError(f'Nonfinite result: {seed}/{arm}')
                    from real_world.training import resolve_device
                    write_json(path,dict(key=key,device=str(resolve_device(a.device)),result=result))
                saved=load_json(path)
                if saved['key']!=key:
                    raise ValueError(f'Stale checkpoint: {path}')
                rows.append(dict(seed=seed,arm=arm,**saved['result']))
        keys=[k for k in rows[0] if k not in ('seed','arm')]
        write_csv(root/(stage+'.csv'),rows)
        paired=contrasts(rows,keys)
        write_csv(root/(stage+'_paired.csv'),paired)
        write_csv(root/(stage+'_contrasts.csv'),summarize(paired,keys))
        if checks:
            write_csv(root/'equivalence.csv',checks)
        print(root/(stage+'.csv'),flush=True)


if __name__=='__main__':
    main()
