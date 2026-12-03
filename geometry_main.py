"""Matched solution-geometry experiments. FedAvg only; frozen paired partitions."""
import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import t as student_t

from experiment import make_task, model_spec, prepare_seed_data
from util.io_utils import load_config
from util.matched_geometry import (MatchRules, find_matched_counts, hist_profiles,
                                   materialize_counts, sampled_w1)
from util.partitioning import (client_bin_count_matrix, cluster_solution_responses,
                               mean_pairwise_transport, partition_clients_iid)
from util.round_tracking import resolve_round_checkpoints
from util.schedules import validate_schedule


ROOT = Path(__file__).resolve().parent
ARMS = ('iid', 'low', 'high')
SEEDS = (0, 1, 42, 999, 2026)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['burgers', 'darcy'], required=True)
    p.add_argument('--stage', choices=['partition', 'probe', 'train', 'all'], default='partition')
    p.add_argument('--device', default='auto')
    p.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    p.add_argument('--viscosity', type=float, default=None, help='Burgers only, default 0.005')
    p.add_argument('--data-path', type=Path, help='override the Darcy HDF5 path')
    p.add_argument('--output-dir', type=Path, help='override the design-specific results root')
    p.add_argument('--match-input', action='store_true',
                   help='new paired design: also match full empirical input W1')
    p.add_argument('--input-mean-tol', type=float, default=None)
    p.add_argument('--input-profile-tol', type=float, default=None)
    p.add_argument('--rounds', type=int, help='default 1000; a shorter horizon is a separate run')
    p.add_argument('--probe-repeats', type=int, default=3)
    p.add_argument('--n-validation', type=int, default=100)
    for key, value in asdict(MatchRules()).items():
        p.add_argument('--' + key.replace('_', '-'), type=type(value), default=value)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='reduced dataset, two rounds, separate outputs')
    args = p.parse_args(argv)
    if not args.match_input and any(x is not None for x in (args.input_mean_tol, args.input_profile_tol)):
        p.error('input tolerances require --match-input')
    args.input_mean_tol = .01 if args.input_mean_tol is None else args.input_mean_tol
    args.input_profile_tol = .03 if args.input_profile_tol is None else args.input_profile_tol
    if not all(np.isfinite(x) and x >= 0 for x in (args.input_mean_tol, args.input_profile_tol)):
        p.error('input tolerances must be finite and nonnegative')
    if args.output_dir is None:
        args.output_dir = ROOT / 'results' / ('input_matched_geometry' if args.match_input else 'matched_geometry')
    if args.task == 'darcy' and args.viscosity is not None:
        p.error('--viscosity is for Burgers only')
    if args.task == 'burgers' and args.data_path is not None:
        p.error('--data-path is for Darcy only')
    if (len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**31 for s in args.seeds)
            or (args.rounds is not None and args.rounds < 1)
            or min(args.probe_repeats, args.n_validation, args.exact_pairs) < 1 or args.candidates < 2):
        p.error('invalid counts or seeds')
    for key in ('min_tv', 'tv_tolerance', 'tv_profile_tolerance', 'entropy_tolerance',
                'min_gap_fraction'):
        if not 0 <= getattr(args, key) <= 1:
            p.error(f'{key} must be in [0, 1]')
    if args.viscosity is None:
        args.viscosity = 0.005
    if not 0 < args.viscosity <= 0.1:
        p.error('--viscosity must be in (0, 0.1]')
    if args.smoke:
        args.seeds, args.n_validation, args.probe_repeats = [0], 4, 1
        args.rounds = 2
    return args


def plan(args):
    if args.task == 'burgers':
        base = load_config(ROOT / 'config/config_burgers.yaml')
        base['viscosity'] = args.viscosity
        if args.smoke:
            base.update(sampling_pool_size=48, n_test=4, n_bins=4, n_clients=4,
                        n_sensors=9, output_grid=9, n_modes=3, model_width=4, model_depth=2)
        knobs = dict(optimizer=base['optimizer'], lr=base['lr'], min_lr=base['min_lr'],
                     lr_schedule=base['lr_schedule'], batch_size=base['training_batch_size'],
                     local_steps=base['local_steps'], n_rounds=base['n_rounds'])
        sizes = (base['sampling_pool_size'], base['n_test'], base['n_clients'], base['n_bins'])
        output = args.output_dir / ('burgers_nu' + format(args.viscosity, 'g').replace('.', 'p'))
    else:
        base = yaml.safe_load((ROOT / 'config/real_darcy.yaml').read_text(encoding='utf-8'))
        if args.data_path is not None:
            base['dataset']['path'] = str(args.data_path.resolve())
        else:
            base['dataset']['path'] = str(ROOT / base['dataset']['path'])
        if args.smoke:
            base['dataset'].update(n_train=48, n_test=4, spatial_stride=16)
            base['model'].update(width=4, modes=2, layers=2)
            base['partition']['n_bins'] = base['federation']['n_clients'] = 4
        knobs = dict(base['training'])
        sizes = (base['dataset']['n_train'], base['dataset']['n_test'],
                 base['federation']['n_clients'], base['partition']['n_bins'])
        output = args.output_dir / 'darcy'
    knobs.update(device=args.device, participation_rate=1.0, log_every=50)
    if args.rounds is not None:
        knobs['n_rounds'] = args.rounds
    if args.smoke:
        knobs.update(batch_size=4, local_steps=2, log_every=1)
    validate_schedule(knobs)
    if args.smoke:
        output = output.parent / 'smoke' / output.name
    if sizes[0] % sizes[2]:
        raise ValueError('training size must divide evenly among clients for this design')
    return base, knobs, sizes, output.resolve()


def array_hash(value):
    value = np.ascontiguousarray(value)
    h = hashlib.sha256(str((value.shape, value.dtype.str)).encode())
    h.update(memoryview(value).cast('B'))
    return h.hexdigest()


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_hash(names):
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in names}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.csv.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def prepare(args, base, sizes, seed):
    n, ntest, _, nb = sizes
    if args.task == 'burgers':
        task = make_task(base)
        raw = prepare_seed_data(base, task, seed)
        vx = task.sample_conditions(args.n_validation, base['seed_base'] + 170000 + seed)
        return dict(train_x=raw['conditions'], train_y=raw['responses'],
                    test_x=raw['test_conditions'], test_y=raw['test_responses'],
                    val_x=vx, val_y=task.solve_batch(vx), bins=raw['solution_bins'],
                    target_mean=0., target_std=1., spec=model_spec(base, task))
    from real_world.datasets import load_public_dataset
    from real_world.benchmark import _normalize_data
    # Keep the original train/test IDs; validation is the next disjoint block
    # of the exact same seeded permutation.
    data = _normalize_data(load_public_dataset(dict(
        base['dataset'], n_test=ntest + args.n_validation)))
    for column in ('x', 'y'):
        data['val_' + column] = data['test_' + column][ntest:]
        data['test_' + column] = data['test_' + column][:ntest]
    data['bins'] = cluster_solution_responses(
        data['train_y'].reshape(n, -1), nb, base['partition']['clustering_seed'],
        base['partition']['clustering_max_iter'])
    return data


def design(args, base, sizes, seed, data, output):
    n, _, k, b = sizes
    bins = data['bins']
    rules = MatchRules(**{key: getattr(args, key) for key in asdict(MatchRules())})
    search_seed = 304001 + seed
    within_bin_seed = 407003 + seed
    spec = dict(version=1, task=args.task, seed=seed, sizes=sizes, rules=asdict(rules),
                train_hashes={name: array_hash(data[name]) for name in ('train_x', 'train_y')},
                label_hash=array_hash(bins.labels), cost_hash=array_hash(bins.response_cost),
                search_seed=search_seed, within_bin_seed=within_bin_seed,
                design_source=source_hash(['util/matched_geometry.py', 'util/partitioning.py']))
    if args.match_input:
        from util.input_matched_geometry import find_input_matched, input_profile, normalized_input_cost
        search_seed += 900001
        within_bin_seed += 900001
        spec.update(version=2, design='full_input_w1_matched', input_mean_tol=args.input_mean_tol,
                    input_profile_tol=args.input_profile_tol, search_seed=search_seed,
                    within_bin_seed=within_bin_seed)
        spec['design_source'].update(source_hash(['util/input_matched_geometry.py']))
    fingerprint = signature(spec)
    path = output / 'partitions' / f'seed_{seed}.json'
    if path.exists():
        frozen = load_json(path)
        if frozen['fingerprint'] != fingerprint:
            raise ValueError(f'{path} does not match this data/design; choose another --output-dir')
    elif args.stage in ('partition', 'all'):
        iid_seed = (base['seed_base'] + 30000 if args.task == 'burgers' else
                    base['partition']['partition_seed_base']) + seed
        iid, _, _ = partition_clients_iid(bins.labels, k, n // k, iid_seed)
        iid_counts = client_bin_count_matrix(bins.labels, iid, b)
        if args.match_input:
            xcost = normalized_input_cost(data['train_x'])
            pair, audit = find_input_matched(
                iid_counts, bins.labels, bins.centroids, bins.response_cost, xcost,
                search_seed, within_bin_seed, rules, args.input_mean_tol, args.input_profile_tol)
        else:
            pair, audit = find_matched_counts(iid_counts, bins.centroids, bins.response_cost,
                                              search_seed, rules)
        frozen = dict(fingerprint=fingerprint, specification=spec, accepted=pair is not None,
                      audit=audit, arms={}, bin_sizes=iid_counts.sum(0).tolist(),
                      quantization_error=bins.quantization_error)
        choices = [('iid', iid)]
        if pair is not None:
            choices.extend((name, materialize_counts(bins.labels, counts, within_bin_seed))
                           for name, counts in zip(('low', 'high'), pair))
        for name, groups in choices:
            counts = client_bin_count_matrix(bins.labels, groups, b)
            tv, profile, entropy = hist_profiles(counts)
            w1 = mean_pairwise_transport(counts / counts.sum(1, keepdims=True), bins.response_cost)
            diameter = bins.response_cost.max()
            frozen['arms'][name] = dict(
                indices=[np.asarray(group).tolist() for group in groups], counts=counts.tolist(),
                metrics=dict(mean_bin_tv=tv, mean_bin_entropy=float(entropy.mean()),
                             solution_w1=w1, solution_w1_over_diameter=float(w1 / diameter),
                             input_sample_w1=sampled_w1(data['train_x'], groups, seed),
                             response_sample_w1=sampled_w1(data['train_y'], groups, seed)),
                sorted_pairwise_tv=profile.tolist(), sorted_bin_entropy=entropy.tolist())
            if args.match_input:
                distances = input_profile(xcost, groups)
                frozen['arms'][name]['sorted_pairwise_full_input_w1'] = distances.tolist()
                frozen['arms'][name]['metrics']['full_input_w1'] = float(distances.mean())
        if args.match_input and pair is not None:
            lo, hi = (frozen['arms'][key] for key in ('low', 'high'))
            profile_delta = np.subtract(hi['sorted_pairwise_full_input_w1'],
                                        lo['sorted_pairwise_full_input_w1'])
            gap = hi['metrics']['solution_w1'] - lo['metrics']['solution_w1']
            if (abs(hi['metrics']['full_input_w1']-lo['metrics']['full_input_w1']) > args.input_mean_tol
                    or np.abs(profile_delta).mean() > args.input_profile_tol
                    or gap <= 0 or gap < audit['required_gap']):
                raise RuntimeError('Materialized partitions failed input/solution verification')
        write_json(path, frozen)
    else:
        raise ValueError(f'Missing frozen partition: {path}. Run --stage partition first.')
    for name, arm in frozen['arms'].items():
        groups = [np.asarray(group) for group in arm['indices']]
        if ([len(group) for group in groups] != [n // k] * k
                or not np.array_equal(np.sort(np.concatenate(groups)), np.arange(n))
                or not np.array_equal(client_bin_count_matrix(bins.labels, groups, b), arm['counts'])):
            raise ValueError(f'{path}: invalid saved {name} allocation')
    print(f"seed={seed} accepted={frozen['accepted']} {frozen['audit']}", flush=True)
    return frozen


def make_initialized_model(args, base, data, seed):
    import torch
    from real_world.models import make_model
    from util.torch_training import TorchCartesianDeepONet
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.task == 'burgers':
        return TorchCartesianDeepONet(base['n_sensors'], data['spec'], seed)
    return make_model(base['model'], data['train_x'].shape[1:], data['train_y'].shape[1:])


def probe(model, shards, data, knobs, n_bins, seed, repeats):
    """Independent branches at initialization, each with empty Adam state."""
    import copy
    import torch
    from sb_cfo.core import mean_gradient, real_vector, train
    device, bs = knobs['device'], knobs['batch_size']
    model = model.to(device)
    def loss(net):
        net.eval()
        total = 0.
        with torch.no_grad():
            for first in range(0, len(data['val_x']), bs):
                x, y = (torch.as_tensor(data['val_' + c][first:first+bs],
                                        dtype=torch.float32, device=device) for c in ('x', 'y'))
                total += float((net(x) - y).square().mean()) * len(x)
        return total / len(data['val_x'])

    before = loss(model)
    weights = torch.tensor([len(c.inputs) for c in shards['iid']], dtype=torch.float64)
    weights /= weights.sum()
    gradient_stats = {}
    for name, clients in shards.items():
        g = torch.stack([mean_gradient(model, c, np.arange(len(c.inputs)), bs, device)
                         for c in clients]).double()
        var = float(weights @ (g - weights @ g).square().sum(1))
        energy = float(weights @ g.square().sum(1))
        gradient_stats[name] = (var, var / max(energy, 1e-24))

    base = real_vector(model.parameters()).double()
    control = dict(n_bins=n_bins, refresh_every=1, samples_per_client_bin=0, strength=0.)
    result = []
    for steps in sorted({1, knobs['local_steps']}):
        for repeat in range(repeats):
            probe_seed = (1700021 + seed + 1579 * repeat) % (2**32 - 100000)
            updates, errors = {}, {}
            for name, clients in shards.items():
                net = copy.deepcopy(model)
                train(net, clients, data['val_x'], data['val_y'],
                      dict(knobs, n_rounds=1, local_steps=steps, log_every=2),
                      control, probe_seed, 'fedavg', [])
                updates[name] = real_vector(net.parameters()).double() - base
                errors[name] = loss(net)
            for name in ARMS:
                result.append(dict(seed=seed, arm=name, local_steps=steps, repeat=repeat,
                                   gradient_variance=gradient_stats[name][0],
                                   normalized_gradient_variance=gradient_stats[name][1],
                                   update_norm=float(updates[name].norm()),
                                   update_distance_to_iid=float((updates[name] - updates['iid']).norm()),
                                   iid_update_norm=float(updates['iid'].norm()),
                                   validation_mse_before=before, validation_mse_after=errors[name],
                                   validation_mse_delta_vs_iid=errors[name]-errors['iid']))
    return result


def contrasts(rows, final_round):
    errors = {(int(r['seed']), r['arm']): float(r['test_error'])
              for r in rows if int(r['round']) == final_round}
    output = []
    for first, second in (('high', 'low'), ('low', 'iid'), ('high', 'iid')):
        seeds = sorted(s for s, a in errors if a == first and (s, second) in errors)
        if not seeds:
            continue
        differences = np.asarray([100 * (errors[s, first] - errors[s, second]) for s in seeds])
        mean = differences.mean()
        half = (student_t.ppf(.975, len(seeds)-1) * differences.std(ddof=1) / np.sqrt(len(seeds))
                if len(seeds) > 1 else None)
        output.append(dict(round=final_round, contrast=f'{first}-{second}', n_seeds=len(seeds),
                           mean_pp=mean, ci95_low_pp=None if half is None else mean-half,
                           ci95_high_pp=None if half is None else mean+half,
                           seed_ids=' '.join(map(str, seeds)),
                           seed_differences_pp=' '.join(format(v, '.10g') for v in differences)))
    return output


def probe_contrasts(rows):
    """Average minibatch repeats within each seed before pairing high and low."""
    output = []
    for steps in sorted({r['local_steps'] for r in rows}):
        subset = [r for r in rows if r['local_steps'] == steps]
        seeds = sorted({r['seed'] for r in subset})
        for metric in ('normalized_gradient_variance', 'update_distance_to_iid', 'validation_mse_after'):
            diffs = []
            for seed in seeds:
                arms = [{r['repeat']: r[metric] for r in subset if r['seed'] == seed and r['arm'] == arm}
                        for arm in ('high', 'low')]
                if not arms[0] or arms[0].keys() != arms[1].keys():
                    raise ValueError('Missing paired probe repeats')
                diffs.append(float(np.mean([arms[0][r]-arms[1][r] for r in arms[0]])))
            mean = float(np.mean(diffs))
            half = (student_t.ppf(.975, len(seeds)-1) * np.std(diffs, ddof=1) / np.sqrt(len(seeds))
                    if len(seeds) > 1 else None)
            output.append(dict(local_steps=steps, metric=metric, contrast='high-low',
                               n_seeds=len(seeds), mean=mean, ci95_low=None if half is None else mean-half,
                               ci95_high=None if half is None else mean+half, seed_ids=' '.join(map(str,seeds)),
                               seed_differences=' '.join(format(v,'.10g') for v in diffs)))
    return output


def run(args):
    base, knobs, sizes, output = plan(args)
    print(f'{args.task} {args.stage}: train/test/K/B={sizes}; seeds={args.seeds}; {output}', flush=True)
    if args.dry_run:
        print(knobs, flush=True)
        return
    stages = ('partition', 'probe', 'train') if args.stage == 'all' else (args.stage,)
    for stage in stages:
        args.stage = stage
        execute_stage(args, base, knobs, sizes, output)


def execute_stage(args, base, knobs, sizes, output):
    stage = args.stage
    n_bins = sizes[-1]
    prepared_darcy = None
    partition_rows, failures, partition_ids, heldout_ids = [], [], {}, {}
    if stage != 'partition':
        import torch
        from real_world.training import resolve_device
        from sb_cfo.core import ClientShard, train
        device = str(resolve_device(knobs['device']))
        knobs = dict(knobs, device=device)
        label = device.replace(':', '')
        subdir = (f'probe_reps{args.probe_repeats}_val{args.n_validation}_{label}' if stage == 'probe'
                  else f'train_r{knobs["n_rounds"]}_{label}')
        destination = output / subdir
        checks = resolve_round_checkpoints(knobs['n_rounds'])
        run_spec = dict(seeds=args.seeds, task=args.task, stage=stage, knobs=knobs, torch=str(torch.__version__),
                        checkpoints=checks, base=base, probe_repeats=args.probe_repeats,
                        n_validation=args.n_validation,
                        source=source_hash(['geometry_main.py', 'sb_cfo/core.py',
                                            'util/schedules.py', 'util/torch_training.py',
                                            'real_world/models.py']))
        run_file = destination / 'run.json'
        if run_file.exists() and load_json(run_file)['signature'] != signature(run_spec):
            raise ValueError(f'{destination} has different run settings or source; use a new --output-dir')
    # All stages verify every requested pair before starting any optimizer work.
    for seed in args.seeds:
        data = (prepared_darcy if prepared_darcy is not None else
                prepare(args, base, sizes, seed))
        if args.task == 'darcy':
            prepared_darcy = data
        frozen = design(args, base, sizes, seed, data, output)
        partition_ids[seed] = signature(frozen)
        if stage != 'partition':
            side = 'val' if stage == 'probe' else 'test'
            heldout_ids[str(seed)] = {key: array_hash(data[key])
                                      for key in (side + '_x', side + '_y')}
        if not frozen['accepted']:
            failures.append(seed)
        for name, arm in frozen['arms'].items():
            partition_rows.append(dict(seed=seed, arm=name, accepted=frozen['accepted'], **arm['metrics']))
    if stage == 'partition':
        name = ('partition_metrics.csv' if tuple(args.seeds) == SEEDS else
                f'partition_metrics_{signature(args.seeds)[:10]}.csv')
        write_csv(output / name, partition_rows)
    if failures:
        raise ValueError(f'No qualifying pair found for seeds {failures}. See frozen audits; '
                         'no training was started. Use a new output directory for a revised design.')
    if stage == 'partition':
        return
    all_ids = {str(seed): value for seed, value in partition_ids.items()}
    manifest = dict(signature=signature(run_spec), specification=run_spec,
                    partitions=all_ids, holdout_hashes=heldout_ids)
    if run_file.exists():
        existing = load_json(run_file)
        if any(existing.get(key) != manifest[key] for key in ('partitions', 'holdout_hashes')):
            raise ValueError('Frozen allocations or evaluation data differ from this existing run')
    write_json(run_file, dict(manifest, complete=False))
    all_rows = []
    for seed in args.seeds:
        data = prepared_darcy if prepared_darcy is not None else prepare(args, base, sizes, seed)
        frozen = load_json(output / 'partitions' / f'seed_{seed}.json')
        if signature(frozen) != partition_ids[seed]:
            raise ValueError('Frozen allocation changed during execution')
        labels = data['bins'].labels
        shards = {}
        for name in ARMS:
            groups = [np.asarray(g) for g in frozen['arms'][name]['indices']]
            shards[name] = [ClientShard(data['train_x'][g], data['train_y'][g], labels[g]) for g in groups]
        model = make_initialized_model(args, base, data, seed)
        if stage == 'probe':
            cache = destination / f'seed_{seed}.json'
            if not cache.exists():
                write_json(cache, probe(model, shards, data, knobs, n_bins, seed, args.probe_repeats))
            all_rows.extend(load_json(cache))
        else:
            import copy
            control = dict(n_bins=n_bins, refresh_every=1, samples_per_client_bin=0, strength=0.)
            for name in ARMS:
                cache = destination / f'seed_{seed}_{name}.csv'
                if cache.exists():
                    with cache.open(encoding='utf-8', newline='') as stream:
                        rows = list(csv.DictReader(stream))
                    if ([int(r['round']) for r in rows] != checks or any(
                            int(r['seed']) != seed or r['arm'] != name or
                            not np.isfinite(float(r['test_error'])) for r in rows)):
                        raise ValueError(f'Invalid completed run: {cache}')
                    print(f'Skip seed={seed} arm={name}', flush=True)
                else:
                    records, _ = train(copy.deepcopy(model), shards[name], data['test_x'], data['test_y'],
                                       knobs, control, seed, 'fedavg', checks,
                                       data['target_mean'], data['target_std'], f'seed={seed} arm={name}')
                    rows = [dict(seed=seed, arm=name, **{key: rec[key] for key in (
                        'round', 'test_error', 'learning_rate', 'optimizer_examples',
                        'local_update_variance', 'gradient_dissimilarity_before', 'elapsed_seconds')})
                            for rec in records]
                    write_csv(cache, rows)
                all_rows.extend(rows)
    write_csv(destination / ('probes.csv' if stage == 'probe' else 'rounds.csv'), all_rows)
    if stage == 'train':
        write_csv(destination / 'paired_summary.csv', contrasts(all_rows, knobs['n_rounds']))
    elif args.match_input:
        write_csv(destination / 'paired_probe_summary.csv', probe_contrasts(all_rows))
    write_json(run_file, dict(manifest, complete=True))
    print(f'Complete: {destination}', flush=True)


if __name__ == '__main__':
    try:
        run(parse_args())
    except (ValueError, RuntimeError, FloatingPointError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
