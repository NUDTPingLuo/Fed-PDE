"""C1: change only the response time of a frozen Burgers snapshot probe."""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from experiment import make_task
from experiment_b import FAMILIES, assignments, bands, bin_stats, rng_seed
from geometry_main import ROOT, array_hash, load_json, signature, source_hash, write_csv, write_json
from util.input_matched_geometry import input_profile, normalized_input_cost
from util.io_utils import load_config
from util.partitioning import cluster_solution_responses


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('partition', 'probe', 'evaluate', 'all'), default='all')
    p.add_argument('--device', default='auto')
    p.add_argument('--output-dir', type=Path, default=ROOT/'results/experiment_c1')
    p.add_argument('--smoke', action='store_true')
    return p.parse_args(argv)


def protocol(smoke):
    cfg = load_config(ROOT/'config/config_burgers.yaml')
    cfg['viscosity'] = .005
    if smoke:
        # Eleven output times retain t=.1 exactly, even in the smoke run.
        cfg.update(n_sensors=11, output_grid=11, n_modes=3, model_width=6, model_depth=2)
    if cfg['n_sensors'] != cfg['output_grid']:
        raise ValueError('C1 requires coincident sensor and solver grids')
    return dict(version=1, base=cfg, times=[0., .1, .5, 1.], root_seed=594021,
                init_seed=74103, pools=2 if smoke else 5, n=32 if smoke else 800,
                bins=4 if smoke else 10, clients=4 if smoke else 10,
                per_family=2 if smoke else 12, families=list(FAMILIES),
                tie_atol=.0001, identity_atol=1e-9,
                source=source_hash(['experiment_c1.py','experiment_b.py','experiment.py',
                                    'geometry_main.py','operator_tasks/tasks.py',
                                    'util/input_matched_geometry.py','util/matched_geometry.py',
                                    'util/partitioning.py','util/torch_training.py']))


def inputs(d, pool):
    task = make_task(d['base'])
    raw = task.sample_conditions(d['n'], rng_seed(d, pool, 1))
    # Periodic solver uses the first nx-1 values and writes u(1)=u(0).
    return task, raw, np.ascontiguousarray(raw[:, :-1])


def freeze(d, pool):
    _, _, x = inputs(d, pool)
    low, high = bands(x)
    costs = [normalized_input_cost(v) for v in (x, low, high)]
    rows = []
    for fam, rep, g in assignments(x, low, high, d, pool):
        raw_w, low_w, high_w = (float(input_profile(c, g).mean()) for c in costs)
        rows.append(dict(id=len(rows), family=fam, rep=rep, groups=g.tolist(), input_w1=raw_w,
                         low_w1=low_w, high_w1=high_w, spectral_w1=(low_w+high_w)/2))
    return dict(protocol=signature(d), pool=pool, input_hash=array_hash(x), rows=rows)


def snapshots(task, raw, x, times):
    nx, nt = len(task.space_grid), len(task.time_grid)
    idx = [int(np.argmin(abs(task.time_grid-t))) for t in times]
    if not np.allclose(task.time_grid[idx], times, rtol=0., atol=1e-12):
        raise ValueError('Requested snapshot time absent from the numerical grid')
    field = task.solve_batch(raw).reshape(len(x), nx, nt)
    if not np.array_equal(field[:, 0], field[:, -1]):
        raise ValueError('Burgers periodic endpoint check failed')
    target = [np.ascontiguousarray(field[:, :-1, j]) for j in idx]
    if times[0] != 0 or not np.array_equal(target[0], x):
        raise ValueError('t=0 physical input/target identity failed')
    return target


def gradient_bank(model, x, y, device):
    """Every per-example MSE gradient once; aggregate these for every frozen split."""
    import torch
    pars = tuple(model.parameters())
    data, target = [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (x, y)]
    bank = np.empty((len(x), sum(p.numel() for p in pars)), dtype=np.float32)
    for i in range(len(x)):
        loss = (model(data[i:i+1])-target[i:i+1]).square().mean()
        grad = torch.autograd.grad(loss, pars)
        bank[i] = torch.cat([v.reshape(-1) for v in grad]).detach().cpu().numpy()
    if not np.isfinite(bank).all():
        raise ValueError('Nonfinite snapshot gradients')
    return bank


def disagreement(bank, groups, global_grad):
    # Client sizes are equal by construction; accumulate gradient means in float64.
    g = np.array([bank[i].mean(axis=0, dtype=np.float64) for i in groups])
    energy = np.square(g).sum(axis=1).mean()
    var = np.square(g-global_grad).sum(axis=1).mean()
    if energy <= 1e-24:
        raise ValueError('Unresolved gradient energy')
    return float(var/energy), float(var), float(energy)


def measure(d, frozen, requested):
    from real_world.training import resolve_device
    from util.torch_training import TorchCartesianDeepONet
    pool, cfg = frozen['pool'], d['base']
    task, raw, x = inputs(d, pool)
    if array_hash(x) != frozen['input_hash']:
        raise ValueError('Input data no longer match frozen pool')
    targets = snapshots(task, raw, x, d['times'])
    device = resolve_device(requested)
    spec = dict(coordinates=task.space_grid[:-1,None], width=cfg['model_width'],
                depth=cfg['model_depth'], activation=cfg['model_activation'])
    model = TorchCartesianDeepONet(x.shape[1], spec, d['init_seed']).to(device).eval()
    def state_hash():
        return signature({k:array_hash(v.detach().cpu().numpy())
                          for k,v in (*model.named_parameters(), *model.named_buffers())})
    state = state_hash()
    rows = []
    for time, y in zip(d['times'], targets):
        print(f'pool {pool}, t={time:g}: measuring full gradients and geometry on {device}', flush=True)
        bank = gradient_bank(model, x, y, device)
        global_g = bank.mean(axis=0, dtype=np.float64)
        cost = normalized_input_cost(y)
        book = cluster_solution_responses(y, d['bins'], rng_seed(d, pool, 4))
        for r in frozen['rows']:
            groups = np.array(r['groups'])
            full = float(input_profile(cost, groups).mean())
            if time == 0 and abs(full-r['input_w1']) > d['identity_atol']:
                raise ValueError(f"t=0 W1 identity failed: pool {pool}, partition {r['id']}")
            grad, var, energy = disagreement(bank, groups, global_g)
            rows.append(dict(pool=pool, time=time, **{k:v for k,v in r.items() if k!='groups'},
                             full_solution_w1=full, solution_bin_w1=bin_stats(book, groups)[2],
                             gradient_disagreement=grad, gradient_variance=var,
                             gradient_energy=energy))
        if state_hash() != state:
            raise RuntimeError('Model or coordinate buffer changed across snapshots')
    return dict(frozen=signature(frozen), model_hash=state, device=str(device), rows=rows)


def rank_stats(rows, atol, baseline):
    def col(k):
        return np.array([r[k] for r in rows])
    x, y, b, g = map(col, (baseline, 'full_solution_w1', 'solution_bin_w1',
                          'gradient_disagreement'))
    i,j = np.triu_indices(len(rows), 1)
    def signs(v):
        delta = v[i]-v[j]
        return np.where(abs(delta)<=atol, 0, np.sign(delta))
    sx,sy,sb,sg = map(signs, (x,y,b,g))
    eligible = (sx!=0) & (sy!=0)
    conflicts = eligible & (sx!=sy)
    resolved = conflicts & (sg!=0)
    def ratio(num,den):
        return float(num/den) if den else None
    def rho(a,b):
        return float(spearmanr(a,b)[0]) if np.ptp(a) and np.ptp(b) else None
    return dict(n_pairs=len(i), n_eligible=int(eligible.sum()), n_conflict=int(conflicts.sum()),
                n_conflict_with_gradient=int(resolved.sum()),
                conflict_rate=ratio(conflicts.sum(),eligible.sum()),
                solution_win_on_conflict=ratio((resolved & (sy==sg)).sum(),resolved.sum()),
                bin_preserves_full_on_conflict=ratio((conflicts & (sb==sy)).sum(), conflicts.sum()),
                rho_input_full=rho(x,y), rho_bin_full=rho(b,y), rho_full_gradient=rho(y,g),
                rho_input_gradient=rho(x,g), rho_bin_gradient=rho(b,g))


def evaluate(d, out, probes):
    all_rows = [r for p in probes for r in p['rows']]
    if len({p['model_hash'] for p in probes}) != 1:
        raise ValueError('Pools did not share a common initialized probe')
    pools, summary = [], []
    for time in d['times']:
        for baseline in ('input_w1','spectral_w1'):
            sub = []
            for pool in range(d['pools']):
                rows = [r for r in all_rows if r['pool']==pool and r['time']==time]
                sub.append(dict(pool=pool, time=time, baseline=baseline,
                                **rank_stats(rows, d['tie_atol'], baseline)))
            pools.extend(sub)
            item = dict(time=time, baseline=baseline, n_pools=len(sub))
            for k in ('n_pairs','n_eligible','n_conflict','n_conflict_with_gradient'):
                item[k+'_total'] = sum(r[k] for r in sub)
            for k in ('conflict_rate','solution_win_on_conflict','bin_preserves_full_on_conflict',
                      'rho_input_full','rho_bin_full','rho_full_gradient','rho_input_gradient',
                      'rho_bin_gradient'):
                vals = [r[k] for r in sub if r[k] is not None]
                item['mean_'+k] = float(np.mean(vals)) if vals else None
                item['n_pools_'+k] = len(vals)
            summary.append(item)
    write_csv(out/'measurements.csv', all_rows)
    write_csv(out/'by_pool.csv', pools)
    write_csv(out/'summary.csv', summary)
    print(f"Summary: {out/'summary.csv'}", flush=True)


def artifact(path, make, enabled):
    if not path.exists():
        if not enabled:
            raise FileNotFoundError(f'Missing {path}; run the preceding stage first')
        payload = make()
        write_json(path, dict(payload=payload, digest=signature(payload)))
    saved = load_json(path)
    if signature(saved['payload']) != saved['digest']:
        raise ValueError(f'Invalid artifact digest: {path}')
    return saved['payload']


def main(argv=None):
    a = cli(argv)
    d = protocol(a.smoke)
    out = a.output_dir/('smoke' if a.smoke else 'formal')/'burgers'
    meta = out/'protocol.json'
    if meta.exists():
        if signature(load_json(meta)) != signature(d):
            raise ValueError('Protocol or source changed; choose a new --output-dir')
    elif a.stage in ('partition','all'):
        write_json(meta,d)
    else:
        raise ValueError('Run --stage partition first')
    frozen, probes = [], []
    for pool in range(d['pools']):
        print(f'Checking input partitions: pool {pool}', flush=True)
        f = artifact(out/f'pool_{pool:02}_freeze.json', lambda: freeze(d,pool),
                     a.stage in ('partition','all'))
        if f['protocol']!=signature(d) or f['pool']!=pool:
            raise ValueError('Frozen partition protocol mismatch')
        frozen.append(f)
    if a.stage=='partition':
        return
    for pool,f in enumerate(frozen):
        p = artifact(out/f'pool_{pool:02}_probe.json', lambda: measure(d,f,a.device),
                     a.stage in ('probe','all'))
        expected = [(pool,t,r['id']) for t in d['times'] for r in f['rows']]
        if p['frozen']!=signature(f) or [(r['pool'],r['time'],r['id']) for r in p['rows']]!=expected:
            raise ValueError('Probe and frozen partitions do not match')
        probes.append(p)
    if a.stage in ('evaluate','all'):
        evaluate(d,out,probes)


if __name__ == '__main__':
    main()
