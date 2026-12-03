"""Experiment A: input-matched frequency splits for the antiderivative operator."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from util.partitioning import bin_histograms, cluster_solution_responses, emd_histogram_distance


ROOT = Path(__file__).resolve().parent
SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])


def make_bases(seed, n, modes, grid):
    """Independent draws of f0 and its exact primitive with u(0)=0."""
    coeff = np.random.default_rng(seed).uniform(-1, 1, (n, 2, modes)) / np.sqrt(modes)
    omega = 2 * np.pi * np.arange(1, modes + 1)[:, None]
    phase = omega * (np.arange(grid) / grid)
    c, s = np.cos(phase), np.sin(phase)
    return (coeff[:, 0] @ c + coeff[:, 1] @ s,
            coeff[:, 0] @ (s / omega) + coeff[:, 1] @ ((1 - c) / omega))


def factorial_pool(bases, freq, amp):
    """Each f0 contributes all four sign variants to BOTH candidate partitions."""
    base_x, base_y = bases
    grid = base_x.shape[1]
    omega = 2 * np.pi * np.array([1, freq])[:, None]
    phase = omega * (np.arange(grid) / grid)
    def expand(base, feature):
        return (base[:, None, :] + amp * (SIGNS @ feature)).reshape(-1, grid)
    signs = np.tile(SIGNS, (len(base_x), 1))
    groups = [[np.flatnonzero(signs[:, j] == sign) for sign in (-1, 1)] for j in (0, 1)]
    return expand(base_x, np.cos(phase)), expand(base_y, np.sin(phase) / omega), groups


def physics_input(x):
    """Input-only strong baseline: inverse derivative on the mean-zero Fourier modes."""
    freq = np.fft.rfftfreq(x.shape[1], d=1 / x.shape[1])
    coeff = np.fft.rfft(x, axis=1)
    coeff[:, 0] = 0
    coeff[:, 1:] /= 2j * np.pi * freq[1:]
    primitive = np.fft.irfft(coeff, n=x.shape[1], axis=1)
    return primitive - primitive[:, :1]


def field_w1(fields, groups):
    """Exact equal-mass empirical W1, with discrete spatial L2 (RMS) ground cost."""
    out = []
    for a, b in groups:
        cost = cdist(fields[a], fields[b]) / np.sqrt(fields.shape[1])
        i, j = linear_sum_assignment(cost)
        out.append(float(cost[i, j].mean()))
    return out


def fit_book(train, bins, seed):
    model = cluster_solution_responses(train, bins, seed)
    # Undo the training-only centring and scalar normalization. Full-field
    # and centroid transport must be in the same units within each space.
    centers = model.centroids * model.response_normalizer + train.mean(axis=0)
    cost = model.response_cost * model.response_normalizer / np.sqrt(train.shape[1])
    return centers, cost


def bin_w1(labels, groups, cost):
    return [emd_histogram_distance(*bin_histograms(labels, pair, len(cost)), cost)
            for pair in groups]


def record(seed, split, k, method, rep, distances, truth):
    d1, dk = distances
    t1, tk = truth
    # A zero high-frequency distance can give a perfect ranking but an
    # undefined ratio. Keep the observation and penalize its magnitude error.
    eps = 1e-11 * t1
    return dict(seed=seed, split=split, k=k, method=method, shuffle=rep,
                w1_freq1=d1, w1_freqk=dk, high_frequency_collapsed=int(dk <= eps),
                ratio_freq1_over_freqk=d1 / dk if dk > eps else None,
                rank_correct=int(d1 > dk + eps),
                tie=int(abs(d1 - dk) <= eps),
                contrast=(d1-dk)/(d1+dk) if d1+dk > eps else 0.,
                contrast_error=abs(((d1-dk)/(d1+dk) if d1+dk > eps else 0.)
                                   - (t1-tk)/(t1+tk)),
                # Absolute cross-space W1 magnitudes are not comparable.
                relative_w1_error=(abs(d1/t1-1)+abs(dk/tk-1))/2
                if method in ('full_solution', 'solution_bins', 'shuffled_solution_bins',
                              'physics_input') else None)


def evaluate_seed(args, seed):
    # Reuse backgrounds across k. Fit equally exposed frequency pairs: pooling
    # all k would overweight mode 1 in the input K-means control.
    base = [make_bases(np.random.SeedSequence([seed, j]), n, args.base_modes, args.grid)
            for j, n in enumerate((args.train_bases, args.val_bases, args.test_bases))]
    rows = []
    for k in args.freqs:
        tx, ty, _ = factorial_pool(base[0], k, args.amplitude)
        xb, yb = fit_book(tx, args.bins, seed), fit_book(ty, args.bins, seed)
        for split_id, split in enumerate(('validation', 'test'), 1):
            x, y, groups = factorial_pool(base[split_id], k, args.amplitude)
            dx, dy, dp = [field_w1(z, groups) for z in (x, y, physics_input(x))]
            t = args.amplitude * np.sqrt(2.)
            # For translated empirical measures the matching by translation
            # attains the lower bound given by the distance between means.
            truth = t / (2*np.pi*np.array([1., k]))
            for observed, target in ((dx, [t,t]), (dy, truth), (dp, truth)):
                np.testing.assert_allclose(observed, target, rtol=1e-8, atol=1e-12)
            def add(method, distances, rep=None):
                rows.append(record(seed, split, k, method, rep, distances, truth))
            add('raw_input', dx)
            add('full_solution', dy)
            add('physics_input', dp)
            for name, fields, (centers, cost) in (('input_bins', x, xb), ('solution_bins', y, yb)):
                labels = cdist(fields, centers, metric='sqeuclidean').argmin(axis=1)
                add(name, bin_w1(labels, groups, cost))
                if name == 'solution_bins':
                    for rep in range(args.shuffles):
                        rng = np.random.default_rng(np.random.SeedSequence([seed, split_id, k, rep, 17]))
                        # Share one permutation across the two partitions; preserve bin sizes.
                        add('shuffled_solution_bins', bin_w1(rng.permutation(labels), groups, cost), rep)
    return rows


def summarize(rows):
    keys = ('split', 'k', 'method')
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[key] for key in keys), {}).setdefault(r['seed'], []).append(r)
    summary = []
    for key, seeds in groups.items():
        row = dict(zip(keys, key), n_seeds=len(seeds))
        for metric in ('w1_freq1', 'w1_freqk', 'rank_correct', 'tie', 'contrast',
                       'contrast_error', 'high_frequency_collapsed', 'relative_w1_error'):
            means = [np.mean([r[metric] for r in reps]) for reps in seeds.values()
                     if reps[0][metric] is not None]
            row['mean_' + metric] = float(np.mean(means)) if means else None
        summary.append(row)
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freqs', type=int, nargs='+', default=[2, 4, 8])
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 42, 999, 2026])
    p.add_argument('--bins', type=int, default=10)
    p.add_argument('--grid', type=int, default=256)
    p.add_argument('--base-modes', type=int, default=8)
    p.add_argument('--amplitude', type=float, default=1.)
    p.add_argument('--train-bases', type=int, default=96)
    p.add_argument('--val-bases', type=int, default=24)
    p.add_argument('--test-bases', type=int, default=48)
    p.add_argument('--shuffles', type=int, default=20)
    p.add_argument('--output-dir', type=Path, help='exact run directory; existing results are protected')
    p.add_argument('--smoke', action='store_true', help='one seed, smaller pools, separate results')
    a = p.parse_args(argv)
    if a.smoke:
        a.seeds, a.train_bases, a.val_bases, a.test_bases, a.shuffles = [0], 12, 4, 6, 2
    if (min(a.freqs) < 2 or a.base_modes < 1 or a.grid <= 2*max(a.base_modes, max(a.freqs))
            or len(set(a.freqs)) != len(a.freqs) or len(set(a.seeds)) != len(a.seeds)
            or min(a.seeds) < 0 or max(a.seeds) >= 2**32
            or not np.isfinite(a.amplitude) or a.amplitude <= 0
            or min(a.train_bases, a.val_bases, a.test_bases, a.shuffles) < 1
            or not 2 <= a.bins < 4*a.train_bases):
        p.error('Invalid grid (must exceed twice the largest mode), frequency, seed, amplitude, bin or pool size')
    if a.output_dir is None:
        a.output_dir = ROOT / 'results' / 'experiment_a' / ('smoke' if a.smoke else 'formal')
    return a


def main(args):
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'Nonempty run directory: {out}. Use a new --output-dir.')
    rows = []
    for seed in args.seeds:
        rows.extend(evaluate_seed(args, seed))
        print(f'seed={seed}: analytical and input-only controls verified', flush=True)
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    for filename, table in [('distances.csv', rows), ('summary.csv', summary)]:
        with (out / filename).open('x', encoding='utf-8', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=table[0])
            w.writeheader()
            w.writerows(table)
    meta = dict(protocol='antiderivative-frequency-v1', numpy=np.__version__, scipy=scipy.__version__,
                settings={k:v for k,v in vars(args).items() if k != 'output_dir'},
                ground_cost='Euclidean / sqrt(grid); periodic endpoint excluded; u(0)=0',
                low_frequency=1, codebooks='one per space, seed and k; training bases only; shared by both splits of clients')
    with (out / 'metadata.json').open('x', encoding='utf-8') as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    print(f'Complete: {out.resolve()}')


if __name__ == '__main__':
    main(parse_args())
