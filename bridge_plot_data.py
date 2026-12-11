"""Load paired Burgers bridge measurements from completed formal runs."""
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent


def interval(values):
    mean = values.mean()
    radius = t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
    return mean, mean - radius, mean + radius


def read(source):
    protocol = json.loads((source / 'protocol.json').read_text(encoding='utf-8'))
    gate = json.loads((source / 'partition_gate.json').read_text(encoding='utf-8'))
    seeds = protocol['seeds']
    if protocol['smoke'] or not gate['passed'] or len(seeds) != 5 or len(set(seeds)) != 5:
        raise ValueError('Expected a completed formal run on five pools.')
    cfg = protocol['config']
    if (cfg['task'], cfg['viscosity'], cfg['n_clients'], cfg['sampling_pool_size'],
            cfg['local_steps']) != ('burgers', .005, 10, 400, 5):
        raise ValueError('Expected low-viscosity Burgers, 10 × 40 capacity and five local steps.')

    def load(stem):
        with (source / (stem + '.csv')).open(newline='', encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    a, p, z = (load(k) for k in ('geometry_arms', 'probe_pairs', 'training_pairs'))
    index = {(int(r['seed']), r['arm']): r for r in a}
    repeats = protocol['probe_repeats']
    probes = {(int(r['seed']), int(r['repeat'])): r for r in p}
    best = {int(r['seed']): r for r in z if r['endpoint'] == 'best_val'}
    assert len(a) == len(index) == 2 * len(seeds)
    assert len(p) == len(probes) == len(seeds) * repeats
    assert len(z) == 2 * len(seeds) and len(best) == len(seeds)
    records = []
    for seed in seeds:
        lo, hi = (index[seed, arm] for arm in ('low', 'high'))
        dx, dy = (float(hi[key]) - float(lo[key]) for key in ('input_w1', 'response_w1'))
        dv = np.mean([float(probes[seed, j]['high']) - float(probes[seed, j]['low'])
                      for j in range(repeats)])
        e = best[seed]
        de = 100 * (float(e['high_test_relative_l2']) - float(e['low_test_relative_l2']))
        assert abs(dx) <= protocol['mean_tol'] and dy >= protocol['min_response_gap']
        assert np.isclose(de, float(e['high_minus_low_pp']))
        records.append((seed, dx, dy, dv, de))
    arr = np.array(records)
    if not np.isfinite(arr).all():
        raise ValueError('Non-finite plotted value.')
    for j, key in enumerate(('probe_summary', 'training_summary'), 3):
        row, = load(key)
        assert int(row['n_pools']) == len(seeds)
        expected = [float(row[k]) for k in ('high_minus_low', 'ci95_low', 'ci95_high')]
        np.testing.assert_allclose(interval(arr[:, j]), expected, rtol=1e-10, atol=1e-12)
    return arr, protocol['mean_tol']
