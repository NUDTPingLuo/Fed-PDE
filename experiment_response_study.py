"""Follow-up analyses on frozen Fed-PDE splits. See docs/response_study.md."""
import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

import best_val_main as bv
import experiment_dual_darcy as dual
import experiment_fig2_fig3_bridge as bridge
from experiment import make_task, model_spec
from geometry_main import ROOT, array_hash, signature, load_json, write_json, write_csv, source_hash
from real_world import training as public
from util import torch_training as operator
from util.partitioning import cluster_solution_responses, bin_histograms, mean_pairwise_transport
from util.response_calibration import (cal, load_fig2, reconstruct, holdouts,
                                       labels_for, MAIN, SIMPLE, seedof, NS)
from util.response_mechanism import InitialProbe, interval, coordinates


def setup(cfg, train, seed, device):
    if 'model' in cfg:
        settings = dict(cfg.get('training',cfg), model=cfg['model'], device=device)
        model = public._model(settings, *train, seed, public.resolve_device(device))
        return model, settings, None
    spec = model_spec(dict(cfg, training_device=device), make_task(cfg))
    dev = operator._device(spec)
    operator._configure_reproducibility(seed, dev)
    model = operator._make_model(train[0], spec, seed, dev)
    return model, dict(cfg, batch_size=cfg['training_batch_size']), spec


def bins(train, b, seed, solution=None):
    def cluster(v):
        return cluster_solution_responses(v.reshape(len(v),-1), b, seed).labels
    y = cluster(train[1]) if solution is None else solution
    return dict(solution=y, input=cluster(train[0]),
                random_bins=np.random.default_rng(seedof(NS,seed,9)).permutation(y))


def paired(out, rows, factors, pairs, metrics):
    """Average repeated allocations within seed BEFORE paired inference."""
    values = {}
    for row in rows:
        key = tuple(row[k] for k in factors)
        block = values.setdefault(key, {})
        for metric in metrics:
            block.setdefault((row['arm'],metric,row['seed']),[]).append(row[metric])
    result = []
    for key, block in values.items():
        seeds = sorted({k[2] for k in block})
        for a,b in pairs:
            for m in metrics:
                diffs = [np.mean(block[a,m,s])-np.mean(block[b,m,s]) for s in seeds]
                result.append(dict(zip(factors,key), first=a,second=b,metric=m,**interval(diffs)))
    write_csv(out,result)


def frozen_plan(src, dest, task, seed, create):
    d, pools, dev, ev = load_fig2(src,task,seed)
    path = dest/'allocations.json'
    if create and not path.exists():
        plan = reconstruct(d,pools,dev,ev)
        write_json(path,dict(plan=plan,digest=signature(plan)))
    if not path.exists():
        raise FileNotFoundError(f'Run geometry first: {path}')
    saved = load_json(path)
    plan = saved['plan']
    if (saved['digest']!=signature(plan) or plan['identity']!=dev['identity']
            or any(plan['choices'][g][m]!=v for g,x in dev['choices'].items() for m,v in x.items())):
        raise ValueError(f'Allocation or protocol changed: {path}')
    return d, pools[2], plan


def geometry(a, task, out):
    rows, pools, manifest = [], [], []
    for seed in a.seeds:
        print(task, seed, 'verify Fig. 2 and freeze baselines', flush=True)
        d, _, plan = frozen_plan(a.source,out/f'seed_{seed}',task,seed,True)
        rows.extend(plan['scores'])
        pools.extend(plan['pool_scores'])
        for r in plan['arms']:
            manifest.append(dict(seed=seed,**{k:v for k,v in r.items() if k!='groups'}))
    d = dict(d, methods=d['methods']+list(SIMPLE),seeds=a.seeds)
    write_csv(out/'calibration.csv',rows)
    write_csv(out/'allocations.csv',manifest)
    write_csv(out/'by_target.csv',list(cal.target_summary(d,rows)))
    write_csv(out/'by_pool.csv',pools)
    write_csv(out/'mae_paired.csv',list(cal.summarize(d,pools)))
    paired(out/'target_paired.csv',[dict(r,arm=r['method']) for r in rows],['grid','target'],
           [(m,'solution') for m in d['methods'] if m!='solution'],['abs_error','hit','achieved'])
    for reps in (1,3):
        ids = {(r['seed'],r['allocation']) for r in manifest if r['rep']<reps
               and r['method'] in MAIN+('random',)}
        print(task, 'training runs for',reps,'rep(s):',len(ids))


def normalized(pair, scale):
    return tuple(((v-m)/s).astype('float32') for v,(m,s) in zip(pair,scale))


def fit(dest, cfg, train, validation, test, scale, groups, seed, device, identity, smoke):
    path = dest/'result.json'
    if path.exists():
        saved = load_json(path)
        if saved['identity']!=identity or not all((dest/f'{k}.pt').is_file() for k in ('best_val','last')):
            raise ValueError(f'Incomplete or incompatible run {dest}')
        return saved['scores']
    dest.mkdir(parents=True,exist_ok=True)
    model, settings, spec = setup(cfg,train,seed,device)
    rounds = 2 if smoke else settings['n_rounds']
    settings.update(n_rounds=rounds)
    bs = settings['batch_size']
    selector = bv.Selector(dest,rounds,1 if smoke else 20,
                           lambda m:bv.relative_l2(m,validation,bs,scale),
                           dict(identity=identity,seed=seed))
    x,y = [[v[g] for g in groups] for v in train]
    if spec is None:
        public.fedavg_train(x,y,settings,seed,on_round_end=selector)
    else:
        operator.fedavg_train(x,y,rounds,settings['local_steps'],settings['lr'],
                              settings['optimizer'],spec,seed,on_round_end=selector)
    scores = dict(best_round=selector.best_round, best_val_l2=selector.best, last_round=rounds)
    for name in ('best_val','last'):
        ck = torch.load(dest/f'{name}.pt',map_location='cpu',weights_only=True)
        if ck['identity']!=identity:
            raise ValueError('Checkpoint belongs to another allocation')
        model.load_state_dict(ck['state_dict'])
        scores[name+'_pp'] = 100*bv.relative_l2(model,test,bs,scale)
    write_json(path,dict(identity=identity,scores=scores,validation_history=selector.history))
    return scores


TERMS = ['H_g','H_mix','H_res','H_cross','V_g','V_mix','V_res','V_cross','update_variance']


def calibrated(a, task, out):
    training = a.stage=='train'
    rows = []
    for seed in a.seeds:
        root = out/f'seed_{seed}'
        d, raw, plan = frozen_plan(a.source,root,task,seed,False)
        cfg = d['base']
        scale = [(float(v.mean()),float(v.std())) for v in raw] if task=='darcy' else [(0.,1.)]*2
        train = normalized(raw,scale) if task=='darcy' else raw
        if training:
            val,test,ids = holdouts(d,seed,plan['identity']['ids'])
            if task=='darcy':
                val,test = normalized(val,scale), normalized(test,scale)
            holds = dict(ids=ids, hashes=[[array_hash(x) for x in p] for p in (val,test)])
            cal.freeze(root/'holdouts.json',holds)
        else:
            model, settings, _ = setup(cfg,train,seed,a.device)
            probe = InitialProbe(model,train,settings,seed,
                                 {k:np.asarray(v) for k,v in plan['labels'].items()})
        for j,r in enumerate(plan['arms']):
            if training and (r['rep']>=a.reps or r['method'] not in MAIN+('random',)):
                continue
            groups = bridge.validate_groups(r['groups'],d['n'],d['clients'])
            digest = array_hash(groups)
            if digest!=r['allocation']:
                raise ValueError('Index mismatch')
            key = signature([plan['identity'],plan['labels'],digest])
            path = root/'probe'/(digest+'.json')
            if not path.exists():
                if training:
                    raise FileNotFoundError(f'Run probe before train: {path}')
                print(task,seed,j+1,len(plan['arms']),r['method'],r['targets'],flush=True)
                write_json(path,dict(key=key,values=probe.measure(groups)))
            saved = load_json(path)
            if saved['key']!=key:
                raise ValueError('Incompatible probe')
            scores = {}
            if training:
                print(task,seed,r['method'],r['targets'],'rep',r['rep'],flush=True)
                scores = fit(root/'training'/digest,cfg,train,val,test,scale[1],groups,seed,
                             a.device,signature([key,holds,a.smoke]),a.smoke)
            for target in r['targets'] or [0.]:
                for basis,terms in saved['values'].items():
                    rows.append(dict(seed=seed,method=r['method'],rep=r['rep'],alpha=r['alpha'],
                                     target=target,arm=str(target),basis=basis,allocation=digest,
                                     input_w1=r['xw'],response_w1=r['yw'],shift=r['excess'],**terms,**scores))
    name = f'train_{a.reps}rep' if training else 'probe'
    write_csv(out/(name+'.csv'),rows)
    metrics = TERMS+['input_w1','response_w1','shift']+(['best_val_pp','last_pp'] if training else [])
    paired(out/(name+'_paired.csv'),[r for r in rows if r['method']!='random'],
           ['method','basis'],[('0.3','0.05'),('0.15','0.05'),('0.3','0.15')],metrics)
    controls = [dict(r,arm=r['method']) for r in rows if r['method']!='random']
    for row in rows:
        if row['method']=='random':
            controls.extend(dict(row,arm='random',target=t) for t in d['targets'])
    paired(out/(name+'_controls.csv'),controls,['target','basis'],
           [('solution','input'),('solution','random'),('input','random')],metrics)

def historical(a, task, out):
    rows = []
    if task=='dual':
        src = a.source/'dual_input_darcy'/'formal'
        cfg = load_json(src/'protocol.json')
        for seed in a.seeds:
            print(task, seed, flush=True)
            folder = src/f'seed_{seed}'
            record, arrays = dual.freeze(cfg,seed,folder,False)
            train = dual.normalized(arrays)[:2]
            model, settings, _ = setup(cfg,train,seed,a.device)
            labels = bins((arrays['x'],arrays['y']),cfg['bins'],seed)
            probe = InitialProbe(model,train,settings,seed,labels)
            for geo in record['metrics']:
                arm = geo['arm']
                g = arrays[arm]
                if not np.array_equal(record['counts'][arm]['bin_counts'],
                                      dual.client_bin_count_matrix(labels['solution'],g,cfg['bins'])):
                    raise ValueError('Changed pressure bins')
                endpoints = {}
                for stage in ('probe','train'):
                    saved = load_json(folder/f'{stage}_{arm}.json')
                    if saved['key']!=signature([record['protocol'],record['hashes'],stage,seed,arm]):
                        raise ValueError('Changed dual experiment')
                    endpoints.update(saved['result'])
                for basis, terms in probe.measure(g).items():
                    rows.append(dict(geo,basis=basis,allocation=array_hash(g),
                                     last_pp=100*endpoints['test_relative_l2'],
                                     archived_update= endpoints['update_variance'],**terms))
        pairs = [('B','A'),('D','C'),('C','A'),('D','B'),('B','C')]
        paired(out/'paired.csv', rows,['basis'],pairs,
               TERMS+['raw_input_w1','pressure_w1','canonical_input_w1','last_pp','archived_update'])
    else:
        for design in ('fig2_fig3_bridge','fig3_fixed_alpha_bridge'):
            src = a.source/design/'formal'
            d = load_json(src/'protocol.json')
            cfg = d['config']
            op = make_task(cfg)
            gate = load_json(src/'partition_gate.json')
            with (src/'probe_pairs.csv').open(encoding='utf-8') as f:
                original = list(csv.DictReader(f))
            for seed in a.seeds:
                print(design, seed,flush=True)
                path = bridge.paths(src,seed)
                payload = load_json(path)
                result = load_json(path.parent/'paired_training.json')
                if not gate['passed'] or gate['allocations'][d['seeds'].index(seed)]!=signature(payload) or result['identity']!=signature(payload):
                    raise ValueError('Bridge gate failed')
                train = bridge.pool(op,cfg['sampling_pool_size'],seed,2)
                bridge.check_payload(payload,d,seed,train)
                ref = bridge.pool(op,d['reference'],seed,1)
                labels = {m:bridge.predict_bins(ref[j],train[j],cfg['n_bins'],seedof(bridge.NS,seed,3,j))
                          for j,m in enumerate(MAIN)}
                labels['random_bins'] = np.random.default_rng(seedof(NS,seed,9)).permutation(labels['solution'])
                model, settings, _ = setup(cfg,train,seed,a.device)
                probe = InitialProbe(model,train,settings,seed,labels)
                for arm in bridge.ARMS:
                    rec = payload['selected'][arm]
                    g = np.asarray(rec['groups'])
                    scores = result['rows'][arm]
                    old = [float(r[arm]) for r in original if int(r['seed'])==seed]
                    if len(old)!=d['probe_repeats']:
                        raise ValueError('Missing archived bridge probes')
                    for basis,terms in probe.measure(g).items():
                        rows.append(dict(seed=seed,design=design,arm=arm,basis=basis,
                                         allocation=array_hash(g),input_w1=rec['input_w1'],
                                         response_w1=rec['response_w1'],archived_update=np.mean(old),
                                         best_val_pp=100*scores['best_val_test_l2'],
                                         last_pp=100*scores['last_test_l2'],**terms))
        paired(out/'paired.csv',rows,['design','basis'],[('high','low')],
               TERMS+['input_w1','response_w1','best_val_pp','last_pp','archived_update'])
    write_csv(out/'diagnostics.csv',rows)


def checkpoint(folder, cfg, seed, name, result, model):
    saved = torch.load(folder/'last.pt',map_location='cpu',weights_only=True)
    if (saved['seed']!=seed or saved['condition']!=name or saved['config']!=cfg or
            saved['round']!=result['last_round']):
        raise ValueError(f'Mismatched last checkpoint: {folder}')
    return coordinates(saved['state_dict'][k] for k,_ in model.named_parameters()).double()


def seven(a, task, out):
    src = a.source/'best_val'/'main'/task
    original = load_json(src/'protocol.json')['config']
    cfg = deepcopy(original)
    formal = task in bv.FORMAL
    part = cfg if formal else cfg['partition']
    shared = None
    rows = []
    if not formal:
        cfg['training']['device'] = a.device
    else:
        cfg['training_device'] = a.device
    for seed in a.seeds:
        dest = out/f'seed_{seed}.json'
        folder = src/f'seed_{seed}'
        print(task,seed,flush=True)
        names = ['iid']+[f'alpha_{x:g}' for x in part['alpha_values']]
        records = [load_json(folder/n/'result.json') for n in names]
        key = signature([original,records,load_json((folder if formal else src)/'split.json')])
        if dest.is_file():
            saved = load_json(dest)
            if saved['key']!=key:
                raise ValueError('Changed best_val inputs')
            rows.extend(saved['rows'])
            continue
        if not formal and shared is None:
            shared = bv.public_data(cfg)
        data = bv.formal_data(cfg,seed) if formal else shared
        split = dict(data['split'], **{f'n_{k}':len(data[k][0]) for k in ('train','val','test')})
        if split!=load_json((folder if formal else src)/'split.json'):
            raise ValueError('Historical validation holdout mismatch')
        train = data['train']
        b = part['n_bins']
        y = train[1].reshape(len(train[1]),-1)
        book = cluster_solution_responses(y,b,cfg['seed_base']+seed+20000 if formal else part['clustering_seed'],
                                          50 if formal else part['clustering_max_iter'])
        if not np.array_equal(book.labels,data['labels']):
            raise ValueError('Mismatched response labels')
        model, settings, _ = setup(cfg,train,seed,a.device)
        labels = bins(train,b,seed,book.labels)
        probe = InitialProbe(model,train,settings,seed,labels)
        k = cfg['n_clients'] if formal else cfg['federation']['n_clients']
        ps = (cfg['seed_base']+30000 if formal else part['partition_seed_base'])+seed
        args = part['min_client_samples'],ps
        block, groups = [], {}
        for name,alpha,row in zip(names,[None]+part['alpha_values'],records):
            g = (bv.partition_clients_iid(book.labels,k,*args) if alpha is None else
                 bv.partition_clients(book.labels,k,alpha,*args))[0]
            groups[name] = [np.asarray(v).tolist() for v in g]
            sizes = list(map(len,g))
            if sizes!=row['client_sizes'] or row['seed']!=seed or row['condition']!=name:
                raise ValueError(f'Client reconstruction failed: {folder/name}')
            params = checkpoint(folder/name,original,seed,name,row,model)
            if alpha is None:
                iid = params
            deviation = float((params-iid).norm()/iid.norm().clamp_min(1e-12))
            distance = mean_pairwise_transport(bin_histograms(book.labels,g,b),book.response_cost)
            for basis,terms in probe.measure(g).items():
                block.append(dict(task=task,seed=seed,arm=name,allocation=signature(groups[name]),
                                  basis=basis,solution_bin_w1=distance,parameter_deviation=deviation,
                                  smallest=min(sizes),largest=max(sizes),max_weight=max(sizes)/sum(sizes),
                                  best_round=row['best_round'],best_val_pp=100*row['best_val_test_l2'],
                                  last_pp=100*row['last_test_l2'],**terms))
        write_json(dest,dict(key=key,rows=block,groups=groups,hashes=[array_hash(x) for x in train]))
        rows.extend(block)
        del probe, model, data, train, y
    write_csv(out/'diagnostics.csv',rows)
    paired(out/'paired.csv',rows,['task','basis'],[(n,'iid') for n in names[1:]],
           TERMS+['solution_bin_w1','parameter_deviation','best_val_pp','last_pp'])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=['geometry','probe','train','history','seven'])
    p.add_argument('--task',default='all')
    p.add_argument('--device',default='auto')
    p.add_argument('--source',type=Path,default=ROOT/'results')
    p.add_argument('--output-dir',type=Path,default=ROOT/'results/response_study')
    p.add_argument('--reps',type=int,choices=[1,3],default=1,help='Training only. 1 uses rep 0.')
    p.add_argument('--smoke',action='store_true',help='First real pool only; two training rounds.')
    a = p.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    a.device = str(public.resolve_device(a.device))
    a.seeds = list(cal.SEEDS[:1] if a.smoke else cal.SEEDS)
    tasks = {'history':('dual','bridge'),'seven':bv.FORMAL+bv.PUBLIC}.get(a.stage,('burgers','darcy'))
    if a.task!='all' and a.task not in tasks:
        p.error(f'Choose all or one of {tasks}')
    if a.stage!='train' and a.reps!=1:
        p.error('--reps applies only to training')
    for task in tasks if a.task=='all' else (a.task,):
        kind = a.stage if a.stage in ('history','seven') else 'fixed'
        out = a.output_dir/('smoke' if a.smoke else 'formal')/kind/task
        out.mkdir(parents=True,exist_ok=True)
        files = ['experiment_response_study.py','util/response_calibration.py','util/response_mechanism.py',
                 'util/partitioning.py','best_val_main.py','experiment_alpha_recalibration.py',
                 'experiment_bin_control.py','experiment_fig2_fig3_bridge.py','experiment_dual_darcy.py',
                 'experiment_c3.py','real_world/models.py','real_world/training.py','util/torch_training.py',
                 'operator_tasks/tasks.py','util/schedules.py','real_world/datasets.py','experiment.py']
        cal.freeze(out/'protocol.json',dict(task=task,seeds=a.seeds,smoke=a.smoke,
                   device=a.device,torch=str(torch.__version__),numpy=np.__version__,
                   source=str(a.source.resolve()),code=source_hash(files)))
        if kind=='fixed':
            (geometry if a.stage=='geometry' else calibrated)(a,task,out)
        else:
            (historical if kind=='history' else seven)(a,task,out)
        print('Done:',out,flush=True)


if __name__=='__main__':
    main()
