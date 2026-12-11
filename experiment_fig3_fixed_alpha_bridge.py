"""Fixed-rule bridge control for Fig. 3: Burgers, input bins, alpha=0.1."""

import argparse
from pathlib import Path

import numpy as np

import experiment_fig2_fig3_bridge as bridge


ALPHA = .1
ALPHA_SLOT = 8  # The 0.1 cell in the original 13-point grid; keep its RNG stream.
DEPENDENCIES = (*bridge.DEPENDENCIES, 'experiment_fig3_fixed_alpha_bridge.py')


def specification(args):
    source = bridge.protocol(argparse.Namespace(smoke=args.smoke, seeds=None, candidates_per_cell=None))
    assert np.isclose(source['alphas'][ALPHA_SLOT], ALPHA, rtol=0, atol=1e-15)
    return {
        **source,
        'design': 'same-rule input-bin bridge',
        'representation': 'input',
        'alphas': [ALPHA],
        'legacy_grid_slot': ALPHA_SLOT,
        'source': bridge.source_hash(DEPENDENCIES),
    }


def freeze_seed(folder, spec, task, seed):
    cfg = spec['config']
    n, k, b = (cfg[key] for key in ('sampling_pool_size', 'n_clients', 'n_bins'))
    target = bridge.paths(folder, seed)
    train = bridge.pool(task, n, seed, 2)
    if target.exists():
        payload = bridge.load_json(target)
        bridge.check_payload(payload, spec, seed, train)
        return payload

    # Use the same input reference and candidate RNG streams as the original
    # bridge. Do not generate or consult any validation or test examples here.
    reference_x = task.sample_conditions(spec['reference'], bridge.seedof(bridge.NS, seed, 1))
    labels = bridge.predict_bins(reference_x, train[0], b, bridge.seedof(bridge.NS, seed, 3, 0))
    xcost, ycost = [bridge.normalized_input_cost(v) for v in train]
    random_y = np.mean([
        bridge.input_profile(ycost, bridge.allocate(
            labels, k, b, None, bridge.seedof(bridge.NS, seed, 8, rep))).mean()
        for rep in range(spec['random_repeats'])
    ])
    allocations, records, input_profiles, response_profiles = [], [], [], []
    for rep in range(spec['candidates_per_cell']):
        g = bridge.validate_groups(
            bridge.allocate(labels, k, b, ALPHA,
                            bridge.seedof(bridge.NS, seed, 4, 0, ALPHA_SLOT, rep)), n, k)
        rng = np.random.default_rng(bridge.seedof(bridge.NS, seed, 5, 0, ALPHA_SLOT, rep))
        g = np.asarray([rng.permutation(client) for client in g])
        xp, yp = (bridge.input_profile(cost, g) for cost in (xcost, ycost))
        input_profiles.append(xp)
        response_profiles.append(yp)
        allocations.append(g)
        records.append(dict(id=ALPHA_SLOT*spec['candidates_per_cell']+rep, representation='input',
                            alpha=ALPHA, replicate=rep, input_w1=float(xp.mean()),
                            response_w1=float(yp.mean()), response_shift=float(yp.mean()-random_y)))

    xp = np.array(input_profiles)
    pair, audit = bridge.choose_pair(xp, np.array([r['response_w1'] for r in records]),
                                     spec['mean_tol'], spec['profile_tol'], spec['min_response_gap'])
    selected = None
    if pair is not None:
        lo, hi = pair
        selected = {
            arm: dict(records[j], groups=allocations[j].tolist(), input_profile=xp[j].tolist(),
                      response_profile=response_profiles[j].tolist())
            for arm, j in zip(bridge.ARMS, pair)
        }
        audit.update(input_mean_gap=float(abs(xp[hi].mean()-xp[lo].mean())),
                     input_profile_mae=float(abs(xp[hi]-xp[lo]).mean()))
    payload = dict(seed=seed, protocol=bridge.signature(spec),
                   train_hashes=[bridge.array_hash(v) for v in train],
                   input_reference_hash=bridge.array_hash(reference_x), random_response_w1=float(random_y),
                   audit=audit, selected=selected)
    bridge.write_csv(target.parent/'candidates.csv', records)
    bridge.freeze(target, payload)
    return payload


def partition(root, spec):
    bridge.freeze(root/'protocol.json', spec)
    task = bridge.make_task(spec['config'])
    results = [freeze_seed(root, spec, task, seed) for seed in spec['seeds']]
    audit_rows = [
        dict(seed=r['seed'], accepted=r['selected'] is not None,
             **{k: r['audit'].get(k) for k in ('candidate_pairs', 'mean_matched', 'profile_matched',
                                              'input_mean_gap', 'input_profile_mae', 'best_response_gap')})
        for r in results
    ]
    bridge.write_csv(root/'geometry_audit.csv', audit_rows)
    bridge.write_csv(root/'geometry_arms.csv', [
        dict(seed=r['seed'], arm=arm,
             **{k: v for k, v in r['selected'][arm].items()
                if k not in ('groups', 'input_profile', 'response_profile')})
        for r in results if r['selected'] is not None for arm in bridge.ARMS
    ])
    passed = sum(row['accepted'] for row in audit_rows)
    bridge.freeze(root/'partition_gate.json', dict(
        passed=passed==len(results), allocations=[bridge.signature(r) for r in results]))
    print(f'Frozen qualifying pairs: {passed}/{len(results)} -> {root}', flush=True)
    if passed != len(results):
        raise SystemExit('At least one planned pool failed; see geometry_audit.csv. No training started.')


def load_prepared(root, current):
    if not (root/'partition_gate.json').is_file():
        raise SystemExit('Run --stage partition first with the same output directory and smoke setting.')
    spec = bridge.load_json(root/'protocol.json')
    if spec != current:
        raise SystemExit('Frozen protocol or source mismatch. Use the original environment or a new output directory.')
    payloads = [bridge.load_json(bridge.paths(root, s)) for s in spec['seeds']]
    gate = dict(passed=True, allocations=[bridge.signature(p) for p in payloads])
    if gate != bridge.load_json(root/'partition_gate.json'):
        raise SystemExit('Allocation gate failed or a frozen allocation changed. No training started.')

    task = bridge.make_task(spec['config'])
    prepared = []
    for seed, p in zip(spec['seeds'], payloads):
        train = bridge.pool(task, spec['config']['sampling_pool_size'], seed, 2)
        bridge.check_payload(p, spec, seed, train)
        lo, hi = (p['selected'][arm] for arm in bridge.ARMS)
        xp = np.asarray([lo['input_profile'], hi['input_profile']])
        if (not all(r['representation'] == 'input' and r['alpha'] == ALPHA for r in (lo, hi))
                or abs(xp[1].mean()-xp[0].mean()) > spec['mean_tol']
                or abs(xp[1]-xp[0]).mean() > spec['profile_tol']
                or hi['response_w1']-lo['response_w1'] < spec['min_response_gap']):
            raise ValueError(f'Same-rule matching check failed for seed {seed}.')
        prepared.append((seed, train, p, {arm: np.asarray(p['selected'][arm]['groups'])
                                          for arm in bridge.ARMS}))
    return task, prepared


def evaluate(root, stage, device_name, spec):
    task, prepared = load_prepared(root, spec)
    from util import torch_training as tr

    cfg = spec['config']
    model = bridge.model_spec(dict(cfg, training_device=device_name), task)
    device = tr._device(model)
    probe_rows, train_rows = [], []
    if stage in ('probe', 'all'):
        for seed, train, _, groups in prepared:
            v = {arm: bridge.probe(train, groups[arm], model, cfg, seed, spec['probe_repeats'])
                 for arm in bridge.ARMS}
            for j, (lo, hi) in enumerate(zip(v['low'], v['high'])):
                probe_rows.append(dict(seed=seed, repeat=j, low=lo, high=hi, high_minus_low=hi-lo))
        bridge.write_csv(root/'probe_pairs.csv', probe_rows)
        bridge.paired_summary(root/'probe_summary.csv', [
            np.mean([r['high_minus_low'] for r in probe_rows if r['seed']==seed]) for seed in spec['seeds']
        ], 'five_step_update_variance')
    if stage in ('train', 'all'):
        for seed, train, payload, groups in prepared:
            r = bridge.fit_pair(bridge.paths(root, seed).parent, train, groups, task, model,
                                spec, seed, bridge.signature(payload), device)
            for endpoint in ('best_val', 'last'):
                lo, hi = (r[arm][endpoint+'_test_l2'] for arm in bridge.ARMS)
                rounds = [r[arm]['best_round'] if endpoint == 'best_val' else cfg['n_rounds']
                          for arm in bridge.ARMS]
                train_rows.append(dict(seed=seed, endpoint=endpoint, low_test_relative_l2=lo,
                                       high_test_relative_l2=hi, high_minus_low_pp=100*(hi-lo),
                                       low_round=rounds[0], high_round=rounds[1]))
        bridge.write_csv(root/'training_pairs.csv', train_rows)
        bridge.paired_summary(root/'training_summary.csv', [
            r['high_minus_low_pp'] for r in train_rows if r['endpoint']=='best_val'
        ], 'best_val_test_error_pp')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('partition', 'probe', 'train', 'all'), default='partition')
    p.add_argument('--device', default='auto')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--output-dir', type=Path, default=bridge.ROOT/'results/fig3_fixed_alpha_bridge')
    args = p.parse_args()
    root = args.output_dir/('smoke' if args.smoke else 'formal')
    spec = specification(args)
    if args.stage in ('partition', 'all'):
        partition(root, spec)
    if args.stage != 'partition':
        evaluate(root, args.stage, args.device, spec)
    print(root, flush=True)


if __name__ == '__main__':
    main()
