"""Validation-selected FedAvg for the seven primary tasks (separate output contract)."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

from util.partitioning import cluster_solution_responses, partition_clients, partition_clients_iid


FORMAL = ('antiderivative', 'diffusion_reaction', 'burgers')
PUBLIC = ('darcy', 'shallow_water', 'cfd_cylinder', 'openfwi')
SPLIT_SEED = 1729


def group_holdout(groups):
    """Reserve 10% (rounded up) of distinct physical units, never individual windows."""
    groups = np.asarray(groups)
    units = np.unique(groups)
    if len(units) < 2:
        raise ValueError('validation requires at least two physical units')
    chosen = np.random.RandomState(SPLIT_SEED).permutation(units)[:math.ceil(len(units) / 10)]
    mask = np.isin(groups, chosen)
    return np.flatnonzero(~mask), np.flatnonzero(mask), chosen.tolist()


def atomic(path, write):
    tmp = path.with_name(path.name + '.tmp')
    write(tmp)
    tmp.replace(path)


def write_json(path, obj):
    atomic(path, lambda p: p.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8'))


def relative_l2(model, pair, batch_size, scale):
    """Dataset-wide L2, in physical units; do not change training state or consume RNG."""
    import torch
    device = next(model.parameters()).device
    x, y = pair
    mean, std = [torch.as_tensor(v, device=device, dtype=torch.float32) for v in scale]
    num, den = torch.zeros(2, device=device, dtype=torch.float64)
    training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                sl = slice(start, start + batch_size)
                bx, by = [torch.as_tensor(v[sl], dtype=torch.float32, device=device) for v in (x, y)]
                num += (((model(bx) - by) * std).square()).sum(dtype=torch.float64)
                den += ((by * std + mean).square()).sum(dtype=torch.float64)
        value = float((num / den.clamp_min(1e-24)).sqrt())
    finally:
        model.train(training)
    if not math.isfinite(value):
        raise ValueError('non-finite evaluation metric')
    return value


class Selector:
    def __init__(self, folder, rounds, every, score, info):
        self.folder, self.rounds, self.every = folder, rounds, every
        self.score, self.info = score, info
        self.best, self.best_round, self.history = math.inf, None, []

    def __call__(self, r, model):
        import torch
        if r % self.every and r != self.rounds:
            return
        value = self.score(model)
        self.history.append(dict(round=r, val_relative_l2=value))
        def save(name):
            payload = dict(self.info, round=r, val_relative_l2=value,
                           state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
            atomic(self.folder / (name + '.pt'), lambda p: torch.save(payload, p))
        if value < self.best:  # earliest round wins an exact tie
            self.best, self.best_round = value, r
            save('best_val')
        if r == self.rounds:
            save('last')
        print(f'  round {r}/{self.rounds}: val={value:.6g}, best={self.best:.6g} @ {self.best_round}', flush=True)


def config(task, device, smoke):
    if task in FORMAL:
        from main import load_experiment_config, prepare_run_config
        cfg = prepare_run_config(load_experiment_config('config/paper_experiments.yaml'),
                                 dict(study='formal', task=task, value=None), smoke=smoke, device=device)
        if smoke:
            cfg.update(n_rounds=2, alpha_values=[0.01])
        return cfg
    from real_world_main import load_manifest, load_task_config
    cfg = load_task_config(load_manifest('config/public_experiments.yaml')[task])
    cfg['training']['device'] = device
    if task == 'cfd_cylinder':
        cfg['dataset']['record_train_groups'] = True
    if smoke:
        cfg['training'].update(n_rounds=2, local_steps=1, batch_size=2)
        cfg['partition'].update(alpha_values=[0.01], n_bins=2, min_client_samples=1)
        cfg['federation']['n_clients'] = 2
        cfg['dataset'].update(n_train=8, n_test=2)
        if task != 'openfwi':
            cfg['dataset']['spatial_stride'] = 4
        if task == 'cfd_cylinder':
            cfg['dataset']['max_windows_per_case'] = 2
        cfg['model']['width'] = 8
        if 'modes' in cfg['model']:
            cfg['model']['modes'] = 4
        cfg['evaluation']['seeds'] = [0]
    return cfg


def formal_data(cfg, seed):
    from experiment import make_task, model_spec
    from util import torch_training as tr
    task = make_task(cfg)
    base = cfg['seed_base'] + seed
    def pool(size, offset):
        x = task.sample_conditions(size, base + offset)
        return x, task.solve_batch(x)
    train = pool(cfg['sampling_pool_size'], 10000)
    val = pool(math.ceil(len(train[0]) / 10), 70000)
    test = pool(cfg['n_test'], 50000)
    labels = cluster_solution_responses(train[1], cfg['n_bins'], base + 20000).labels
    spec = model_spec(cfg, task)
    def fit(x, y, seed, callback):
        tr.fedavg_train(x, y, cfg['n_rounds'], cfg['local_steps'], cfg['lr'],
                        cfg['optimizer'], spec, seed, on_round_end=callback)
    def build():
        return tr.TorchCartesianDeepONet(train[0].shape[1], spec, seed).to(tr._device(spec))
    return dict(train=train, val=val, test=test, labels=labels, scale=(0., 1.),
                split=dict(train_rng=base+10000, val_rng=base+70000, test_rng=base+50000),
                extra=dict(branch_dim=train[0].shape[1], coordinates=task.output_coordinates.tolist()),
                fit=fit, build=build)


def public_data(cfg):
    import torch
    from real_world.datasets import load_public_dataset
    from real_world.benchmark import _normalization
    from real_world.models import make_model
    from real_world.training import fedavg_train, resolve_device
    raw = load_public_dataset(cfg['dataset'])
    groups = raw.metadata.get('train_window_cases')
    if cfg['task'] == 'cfd_cylinder' and (groups is None or len(groups) != len(raw.train_inputs)):
        raise ValueError('cylinder validation requires window-to-case identities')
    i, v, units = group_holdout(groups if groups is not None else np.arange(len(raw.train_inputs)))
    def normalized(arr, test):
        train = arr[i]
        mean, std = _normalization(train)
        train -= mean
        train /= std
        return train, (arr[v]-mean)/std, (test-mean)/std, mean, std
    x, vx, tx, xm, xs = normalized(raw.train_inputs, raw.test_inputs)
    y, vy, ty, ym, ys = normalized(raw.train_targets, raw.test_targets)
    part = cfg['partition']
    labels = cluster_solution_responses(y.reshape(len(y), -1), part['n_bins'],
                                        part['clustering_seed'], part['clustering_max_iter']).labels
    tc = dict(cfg['training'], model=cfg['model'])
    def fit(x, y, seed, callback):
        fedavg_train(x, y, tc, seed, on_round_end=callback)
    def build():
        return make_model(cfg['model'], x.shape[1:], y.shape[1:]).to(resolve_device(tc['device']))
    return dict(train=(x,y), val=(vx,vy), test=(tx,ty), labels=labels, scale=(ym,ys),
                split=dict(holdout_seed=SPLIT_SEED, validation_units=units,
                           validation_indices=v.tolist(), train_indices=i.tolist()),
                extra=dict(input_shape=list(x.shape[1:]), target_shape=list(y.shape[1:]),
                           input_mean=torch.from_numpy(xm), input_std=torch.from_numpy(xs),
                           target_mean=torch.from_numpy(ym), target_std=torch.from_numpy(ys)),
                fit=fit, build=build)


def summarize(path, rows):
    iid = {r['seed']: r for r in rows if r['condition']=='iid'}
    output = []
    for condition in dict.fromkeys(r['condition'] for r in rows if r['condition']!='iid'):
        group = [r for r in rows if r['condition']==condition]
        for endpoint in ('best_val','last'):
            key = endpoint + '_test_l2'
            ref = np.array([iid[r['seed']][key] for r in group])
            non = np.array([r[key] for r in group])
            d = 100 * (non-ref)
            h = student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/math.sqrt(len(d)) if len(d)>1 else None
            output.append(dict(condition=condition, endpoint=endpoint, n_seeds=len(d),
                               iid_mean=ref.mean(), non_iid_mean=non.mean(), paired_pp=d.mean(),
                               ci95_low_pp=None if h is None else d.mean()-h,
                               ci95_high_pp=None if h is None else d.mean()+h))
    def write(p):
        with p.open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=output[0].keys())
            w.writeheader()
            w.writerows(output)
    atomic(path, write)


def run(task, root, device, smoke, dry):
    cfg = config(task, device, smoke)
    formal = task in FORMAL
    rounds = cfg['n_rounds'] if formal else cfg['training']['n_rounds']
    every = 1 if smoke else 20
    seeds = cfg['seeds'] if formal else cfg['evaluation']['seeds']
    part = cfg if formal else cfg['partition']
    alphas = [None] + part['alpha_values']
    folder = root / ('smoke' if smoke else 'main') / task
    print(f'{task}: {len(seeds)} seeds x {len(alphas)} conditions, {rounds} rounds, validate every {every} -> {folder}', flush=True)
    if dry:
        return
    import torch
    folder.mkdir(parents=True, exist_ok=True)
    protocol = dict(version=1, config=cfg, interval=every, val_fraction=.1,
                    public_holdout_seed=SPLIT_SEED, formal_val_rng_offset=70000)
    manifest = folder / 'protocol.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != protocol:
        raise ValueError(f'protocol mismatch in {folder}; use a new --output-dir')
    write_json(manifest, protocol)
    public = None
    all_rows = []
    for seed in seeds:
        data = None
        for alpha in alphas:
            name = 'iid' if alpha is None else f'alpha_{alpha:g}'
            dest = folder / f'seed_{seed}' / name
            rowfile = dest / 'result.json'
            if all((dest / f).is_file() for f in ('result.json','best_val.pt','last.pt')):
                all_rows.append(json.loads(rowfile.read_text(encoding='utf-8')))
                continue
            dest.mkdir(parents=True, exist_ok=True)
            print(f'{task}: seed={seed} {name}', flush=True)
            if data is None:
                if not formal and public is None:
                    public = public_data(cfg)
                data = formal_data(cfg, seed) if formal else public
                write_json((dest.parent if formal else folder) / 'split.json', dict(
                    data['split'], **{f'n_{k}':len(data[k][0]) for k in ('train','val','test')}))
            clients = cfg['n_clients'] if formal else cfg['federation']['n_clients']
            ps = (cfg['seed_base']+30000 if formal else part['partition_seed_base']) + seed
            args = (part['min_client_samples'], ps)
            indices, _, _ = (partition_clients_iid(data['labels'], clients, *args) if alpha is None else
                             partition_clients(data['labels'], clients, alpha, *args))
            bs = cfg['training_batch_size'] if formal else cfg['training']['batch_size']
            def score(model, key):
                return relative_l2(model, data[key], bs, data['scale'])
            selector = Selector(dest, rounds, every, lambda m: score(m, 'val'),
                                dict(task=task, config=cfg, seed=seed, condition=name, **data['extra']))
            x,y = data['train']
            data['fit']([x[j] for j in indices], [y[j] for j in indices], seed, selector)
            # Selection is now frozen. Test data is never passed to the training callback.
            model = data['build']()
            row = dict(seed=seed, condition=name, best_round=selector.best_round,
                       best_val_l2=selector.best, last_round=rounds,
                       validation_history=selector.history, client_sizes=[len(j) for j in indices])
            for endpoint in ('best_val','last'):
                ckpt = torch.load(dest / (endpoint+'.pt'), map_location='cpu', weights_only=True)
                model.load_state_dict(ckpt['state_dict'])
                row[endpoint+'_test_l2'] = score(model, 'test')
            del model
            write_json(rowfile, row)
            all_rows.append(row)
    summarize(folder/'paired_summary.csv', all_rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=('all','formal','public')+FORMAL+PUBLIC, default='all')
    p.add_argument('--device', default='auto')
    p.add_argument('--output-dir', type=Path, default=Path('results/best_val'))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--dry-run', action='store_true')
    opt = p.parse_args()
    for task in {'all':FORMAL+PUBLIC,'formal':FORMAL,'public':PUBLIC}.get(opt.task,(opt.task,)):
        run(task, opt.output_dir, opt.device, opt.smoke, opt.dry_run)
