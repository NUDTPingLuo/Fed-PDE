"""Prospective target-shift control: capacity-matched input vs response bins."""
import argparse
from pathlib import Path

import numpy as np

from experiment import make_task, model_spec
from experiment_c1 import artifact
from geometry_main import ROOT, SEEDS, array_hash, make_initialized_model, plan, signature, source_hash, write_csv, write_json, load_json
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.partitioning import cluster_solution_responses


def seedof(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def fields(a,base,d,i):
    lens=[d['reference'],d['n'],d['n'],d['test']]
    ids=None
    if a.task=='darcy':
        import h5py
        cfg=base['dataset']
        with h5py.File(cfg['path'],'r') as h:
            total=len(h['nu']); block=sum(lens)
            if len(d['seeds'])*block>total:
                raise ValueError('Insufficient disjoint Darcy cases')
            ids=np.random.default_rng(613407).permutation(total)[i*block:(i+1)*block]
            order=np.argsort(ids); restore=np.argsort(order); stride=cfg['spatial_stride']
            def read(key):
                ds=h[key]
                v=(ds[ids[order],::stride,::stride] if ds.ndim==3 else
                   ds[ids[order],-1,::stride,::stride])
                return np.asarray(v[restore,None],dtype=np.float32)
            x,y=read('nu'),read('tensor')
    else:
        op=make_task(base)
        x=op.sample_conditions(sum(lens),seedof(613407,i))
        # Burgers time stepping uses batch maximum speed: solve splits separately.
        xs=np.split(x,np.cumsum(lens)[:-1])
        return list(zip(xs,[op.solve_batch(v) for v in xs])),ids
    return list(zip(np.split(x,np.cumsum(lens)[:-1]),np.split(y,np.cumsum(lens)[:-1]))),ids


def feature(method,x,y):
    if method=='coarse_resistance':
        # Harmonic permeability in nonoverlapping 2x2 blocks, as a scalar proxy;
        # not the exact effective tensor or a pressure solve.
        n,_,h,w=x.shape
        if h%2 or w%2 or np.min(x)<=0:
            raise ValueError('Coarse permeability requires a positive even-sized grid')
        v=1/(1/x.reshape(n,h//2,2,w//2,2)).mean(axis=(2,4))
    else:
        v=x if method=='input' else y
    return np.asarray(v,dtype=float).reshape(len(v),-1)


def predict_bins(ref,v,b,seed):
    book=cluster_solution_responses(ref,b,seed)
    z=(v-ref.mean(axis=0))/book.response_normalizer
    return (np.sum(book.centroids**2,axis=1)-2*z@book.centroids.T).argmin(axis=1)


def allocate(labels,k,b,alpha,seed):
    """Sequential Dirichlet preference x remaining slots; uniform within each bin."""
    rng=np.random.default_rng(seed)
    n=len(labels)
    if n%k: raise ValueError('Equal capacity is required')
    if alpha is None:
        return rng.permutation(n).reshape(k,-1)
    order=rng.permutation(n); u=rng.random(n)
    pref=rng.dirichlet(np.full(k,alpha),size=b)
    room=np.full(k,n//k); groups=[[] for _ in range(k)]
    for idx,t in zip(order,u):
        prob=np.maximum(pref[labels[idx]],1.e-200)*room
        avail=np.flatnonzero(room); cdf=np.cumsum(prob[avail])
        j=avail[min(np.searchsorted(cdf,t*cdf[-1],side='right'),len(avail)-1)]
        groups[j].append(int(idx)); room[j]-=1
    return np.asarray(groups)


def grid(d,split,pool,ref,seed):
    x,y=pool; xc,yc=normalized_input_cost(x),normalized_input_cost(y)
    def metric(c,g): return float(input_profile(c,g).mean())
    rows=[]; groups={}
    for rep in range(d['reps']):
        common=seedof(seed,split,rep,290)
        g=allocate(np.zeros(len(x),int),d['clients'],d['bins'],None,common)
        groups['random',0.,rep]=g
        rows.append(dict(method='random',alpha=0.,rep=rep,xw=metric(xc,g),yw=metric(yc,g),excess=0.))
    null=[r['yw'] for r in rows]
    for method in d['methods']:
        labels=predict_bins(feature(method,*ref),feature(method,x,y),d['bins'],seed)
        for alpha in d['alphas']:
            for rep in range(d['reps']):
                g=allocate(labels,d['clients'],d['bins'],alpha,seedof(seed,split,rep,290))
                if not np.array_equal(np.sort(g.ravel()),np.arange(len(x))):
                    raise RuntimeError('Not an exhaustive partition')
                w=metric(yc,g)
                rows.append(dict(method=method,alpha=alpha,rep=rep,xw=metric(xc,g),yw=w,excess=w-null[rep]))
                groups[method,alpha,rep]=g
    return rows,groups


def choose(d,rows):
    chosen={}
    for m in d['methods']:
        means={a:np.mean([r['excess'] for r in rows if (r['method'],r['alpha'])==(m,a)])
               for a in d['alphas']}
        chosen[m]=[min(means,key=lambda a:abs(means[a]-t)) for t in d['targets']]
    return chosen


def geometry(d,pools,seed,ids):
    ref,cal,ev,test=pools
    dev,_=grid(d,1,cal,ref,seed)
    chosen=choose(d,dev)  # no evaluation scores or test fields enter this decision
    scores,gs=grid(d,2,ev,ref,seed)
    rows=[]; arms={'random':gs['random',0.,0].tolist()}
    for m in d['methods']:
        for target,a in zip(d['targets'],chosen[m]):
            for r in scores:
                if (r['method'],r['alpha'])==(m,a):
                    err=r['excess']-target
                    rows.append(dict(seed=seed,target=target,**r,error=err,abs_error=abs(err),
                                     hit=int(abs(err)<=d['tol'])))
            arms[f'{m}_{a}']=gs[m,a,0].tolist()
    return dict(protocol=signature(d),seed=seed,ids=None if ids is None else ids.tolist(),
                hashes=[[array_hash(v) for v in p] for p in pools],calibration=dev,
                chosen=chosen,raw=scores,targets=rows,arms=arms)


def downstream(stage,a,base,knobs,seed,ev,test,g):
    from real_world.training import resolve_device
    import torch
    from experiment_c3 import one_partition,vector
    from sb_cfo.core import ClientShard,train
    device=resolve_device(a.device); knobs=dict(knobs,device=str(device),local_steps=5)
    x,y=ev; tx,ty=test; ym,ys=0.,1.
    data={}
    if a.task=='burgers':
        data['spec']=model_spec(base,make_task(base))
    else:
        xm,xs=float(x.mean()),float(x.std()); ym,ys=float(y.mean()),float(y.std())
        x,tx=(x-xm)/xs,(tx-xm)/xs; y,ty=(y-ym)/ys,(ty-ym)/ys
    model=make_initialized_model(a,base,dict(data,train_x=x,train_y=y),seed).to(device)
    if stage=='probe':
        from real_world.training import _batch_indices,_state
        batches=np.asarray([list(_batch_indices(len(v),knobs['batch_size'],5,
                            np.random.RandomState(seed+1009*(i+1)))) for i,v in enumerate(g)])
        return one_partition(model,_state(model),vector(model),torch.as_tensor(x,dtype=torch.float32,device=device),
                torch.as_tensor(y,dtype=torch.float32,device=device),g,batches,knobs)
    shards=[ClientShard(x[v],y[v],np.zeros(len(v),dtype=int)) for v in g]
    rec,_=train(model,shards,tx,ty,knobs,dict(n_bins=1,strength=0.,refresh_every=1,samples_per_client_bin=0),
                seed,'fedavg',[knobs['n_rounds']],ym,ys,'bin_control')
    return dict(test_relative_l2=rec[-1]['test_error'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',choices=['burgers','darcy'],required=True)
    p.add_argument('--stage',choices=['geometry','probe','train','all'],default='geometry')
    p.add_argument('--device',default='auto'); p.add_argument('--data-path',type=Path)
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/bin_control')
    p.add_argument('--rounds',type=int); p.add_argument('--smoke',action='store_true')
    a=p.parse_args(argv); a.viscosity=.005
    if a.data_path and a.task!='darcy': p.error('--data-path is Darcy-only')
    base,knobs,_,_=plan(a)
    if a.smoke and a.rounds is None: knobs['n_rounds']=2
    out=a.output_dir/('smoke' if a.smoke else 'formal')/a.task
    d=dict(task=a.task,base=base,knobs={k:v for k,v in knobs.items() if k!='device'},
           seeds=[42] if a.smoke else list(SEEDS),clients=4 if a.smoke else 10,bins=4 if a.smoke else 10,
           reference=32 if a.smoke else 160,n=48 if a.smoke else 400,test=8 if a.smoke else 100,
           methods=['input','solution']+(['coarse_resistance'] if a.task=='darcy' else []),
           targets=[.05,.15,.30],tol=.05,alphas=[10.,1.,.1,.01],reps=2 if a.smoke else 3,
           steps=5,source=source_hash(['experiment_bin_control.py','geometry_main.py','sb_cfo/core.py',
           'experiment_c3.py','util/input_matched_geometry.py','operator_tasks/tasks.py','util/partitioning.py',
           'real_world/models.py','util/torch_training.py','util/schedules.py']))
    meta=out/'protocol.json'
    if meta.exists() and load_json(meta)!=d: raise ValueError('Changed protocol: choose a new --output-dir')
    if not meta.exists() and a.stage not in ('geometry','all'): raise ValueError('Run --stage geometry first')
    write_json(meta,d)
    for stage in (['geometry','probe','train'] if a.stage=='all' else [a.stage]):
        results=[]; raw=[]; paired=[]
        for i,seed in enumerate(d['seeds']):
            print(f'{stage} {a.task} seed={seed}',flush=True)
            pools,ids=fields(a,base,d,i)
            f=artifact(out/f'seed_{seed}_geometry.json',lambda:geometry(d,pools,seed,ids),stage=='geometry')
            if f['protocol']!=signature(d) or f['hashes']!=[[array_hash(v) for v in pp] for pp in pools]:
                raise ValueError('Changed data or stale partition')
            if stage=='geometry':
                results.extend(f['targets']);raw.extend(dict(seed=seed,**r) for r in f['raw'])
                for m in d['methods']:
                    rr=[r for r in f['targets'] if r['method']==m]
                    yy=[np.mean([r['excess'] for r in rr if r['target']==t]) for t in d['targets']]
                    paired.append(dict(seed=seed,method=m,mae=float(np.mean([r['abs_error'] for r in rr])),
                                       hit_rate=float(np.mean([r['hit'] for r in rr])),
                                       achieved_span=yy[-1]-yy[0],ordered=int(np.all(np.diff(yy)>0))))
            else:
                for arm,indices in f['arms'].items():
                    g=np.array(indices); key=signature([f['protocol'],array_hash(g),stage,str(a.device),f['hashes']])
                    print(f'  {arm}',flush=True)
                    fn=out/f'seed_{seed}_{stage}_{arm}.json'
                    r=artifact(fn,lambda:dict(key=key,**downstream(stage,a,base,knobs,seed,pools[2],pools[3],g)),True)
                    if r['key']!=key: raise ValueError('Different cached downstream run')
                    targets=[t for m in d['methods'] for t,al in zip(d['targets'],f['chosen'][m]) if arm==f'{m}_{al}']
                    results.append(dict(seed=seed,arm=arm,targets=';'.join(map(str,targets)),**{k:v for k,v in r.items() if k!='key'}))
        write_csv(out/(stage+'.csv'),results)
        if stage=='geometry':
            write_csv(out/'alpha_sweep.csv',raw);write_csv(out/'by_pool.csv',paired)
            target_rows=[]
            for m in d['methods']:
                for t in d['targets']:
                    per_pool=[[r for r in results if r['method']==m and r['target']==t and r['seed']==s]
                              for s in d['seeds']]
                    achieved=[np.mean([r['excess'] for r in block]) for block in per_pool]
                    target_rows.append(dict(method=m,target=t,n_pools=len(achieved),
                        mean_achieved=float(np.mean(achieved)),mean_bias=float(np.mean(achieved)-t),
                        between_pool_sd=float(np.std(achieved,ddof=1)) if len(achieved)>1 else None,
                        mae=float(np.mean([[r['abs_error'] for r in block] for block in per_pool])),
                        hit_rate=float(np.mean([[r['hit'] for r in block] for block in per_pool]))))
            write_csv(out/'by_target.csv',target_rows)
            target_rows=[]
            for m in d['methods']:
                for t in d['targets']:
                    per_pool=[[r for r in results if r['method']==m and r['target']==t and r['seed']==s]
                              for s in d['seeds']]
                    achieved=[np.mean([r['excess'] for r in block]) for block in per_pool]
                    target_rows.append(dict(method=m,target=t,n_pools=len(achieved),
                        mean_achieved=float(np.mean(achieved)),mean_bias=float(np.mean(achieved)-t),
                        between_pool_sd=float(np.std(achieved,ddof=1)) if len(achieved)>1 else None,
                        mae=float(np.mean([[r['abs_error'] for r in block] for block in per_pool])),
                        hit_rate=float(np.mean([[r['hit'] for r in block] for block in per_pool]))))
            write_csv(out/'by_target.csv',target_rows)
            comparisons=[]
            for baseline in [m for m in d['methods'] if m!='solution']:
                v=[next(r['mae'] for r in paired if r['seed']==s and r['method']==baseline)-
                   next(r['mae'] for r in paired if r['seed']==s and r['method']=='solution') for s in d['seeds']]
                comparisons.append(dict(baseline=baseline,pools=len(v),mean_mae_gain=float(np.mean(v)),
                                        positive_pools=sum(x>0 for x in v),paired_gains=';'.join(map(str,v))))
            write_csv(out/'paired_summary.csv',comparisons)
        print(out/(stage+'.csv'),flush=True)


if __name__=='__main__': main()
