"""Matched client allocations. Search uses training geometry, never model outputs."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .partitioning import mean_pairwise_transport, pairwise_euclidean


@dataclass(frozen=True)
class MatchRules:
    candidates: int = 768
    exact_pairs: int = 64
    min_tv: float = 0.12
    tv_tolerance: float = 0.02
    tv_profile_tolerance: float = 0.06
    entropy_tolerance: float = 0.08
    min_gap_fraction: float = 0.025


def hist_profiles(counts):
    """Mean pairwise TV and sorted TV/normalized entropy profiles."""
    hist = counts / counts.sum(axis=1, keepdims=True)
    i, j = np.triu_indices(len(hist), 1)
    tv = np.sort(np.abs(hist[i] - hist[j]).sum(1) / 2)
    logs = np.log(np.where(hist > 0, hist, 1.0))
    entropy = np.sort(-(hist * logs).sum(1) / np.log(hist.shape[1]))
    return float(tv.mean()), tv, entropy


def _packed(column_sums, rows, rng):
    """Place contiguous bin blocks into fixed client capacities."""
    counts = np.zeros((len(rows), len(column_sums)), dtype=np.int64)
    clients = np.repeat(np.arange(len(rows)), rows)
    labels = np.repeat(np.arange(len(column_sums)), column_sums)
    labels = labels[np.argsort(rng.permutation(len(column_sums))[labels], kind='stable')]
    np.add.at(counts, (clients, labels), 1)
    return counts


def _exchange(counts, rng):
    k, l = rng.choice(counts.shape[0], 2, replace=False)
    b = rng.choice(np.flatnonzero(counts[k]))
    others = np.flatnonzero(counts[l])
    others = others[others != b]
    if not len(others):
        return
    c = rng.choice(others)
    upper = min(counts[k, b], counts[l, c])
    step = rng.integers(1, upper + 1)
    counts[k, b] -= step
    counts[l, c] -= step
    counts[k, c] += step
    counts[l, b] += step


def _sliced_scores(histograms, centroids):
    """Cheap shortlist by averaged projected W1 along centroid differences."""
    i, j = np.triu_indices(len(centroids), 1)
    differences = centroids[i] - centroids[j]
    norm = np.linalg.norm(differences, axis=1)
    if not np.any(norm > 0):
        raise ValueError('bin centroids have zero diameter')
    directions = differences[norm > 0] / norm[norm > 0, None]
    projection = directions @ centroids.T
    order = np.argsort(projection, axis=1)
    delta = np.diff(np.take_along_axis(projection, order, axis=1), axis=1)
    k, l = np.triu_indices(histograms.shape[1], 1)
    mass = histograms[:, k] - histograms[:, l]
    cdf = np.cumsum(mass[:, :, order], axis=-1)[..., :-1]
    return (np.abs(cdf) * delta).sum(-1).mean(axis=(1, 2))


def find_matched_counts(iid_counts, centroids, cost, seed, rules):
    """Return a feasible pair and diagnostics, or None for both designs on failure.

    Candidate walk preserves integer margins; matching uses geometry-free TV and
    entropy. Sliced W1 shortlists pairs, but acceptance uses exact discrete W1.
    Search is finite: no-pair is not a proof of infeasibility.
    """
    iid_counts = np.asarray(iid_counts)
    rows, columns = iid_counts.sum(1), iid_counts.sum(0)
    rng = np.random.default_rng(seed)
    candidates, seen = [], set()

    def add(counts):
        token = counts.tobytes()
        if token not in seen:
            candidates.append(counts.copy())
            seen.add(token)

    # Both ends of the concentration spectrum; walk length is randomized so
    # candidates have a range of overlaps rather than one characteristic TV.
    chain_count = (rules.candidates + 11) // 12
    for chain in range(chain_count):
        counts = _packed(columns, rows, rng) if chain % 3 != 2 else iid_counts.copy()
        for position in range(12):
            if position:
                for _ in range(rng.integers(2, 18)):
                    _exchange(counts, rng)
            add(counts)
            if len(candidates) >= rules.candidates:
                break
        if len(candidates) >= rules.candidates:
            break
    tv, profiles, entropy = map(np.asarray, zip(*(hist_profiles(c) for c in candidates)))
    left, right = np.triu_indices(len(candidates), 1)
    eligible = ((np.abs(tv[left] - tv[right]) <= rules.tv_tolerance)
                & (np.minimum(tv[left], tv[right]) >= rules.min_tv))
    left, right = left[eligible], right[eligible]
    eligible = ((np.mean(np.abs(profiles[left] - profiles[right]), axis=1)
                 <= rules.tv_profile_tolerance)
                & (np.mean(np.abs(entropy[left] - entropy[right]), axis=1)
                   <= rules.entropy_tolerance))
    left, right = left[eligible], right[eligible]
    audit = dict(n_candidates=len(candidates), n_skew_matched_pairs=len(left),
                 candidate_mean_tv_range=[float(tv.min()), float(tv.max())],
                 exact_pairs_checked=0, best_gap=None,
                 required_gap=float(cost.max() * rules.min_gap_fraction))
    if not len(left):
        return None, audit
    hist = np.asarray(candidates) / rows[None, :, None]
    scores = _sliced_scores(hist, centroids)
    ranked = np.argsort(-np.abs(scores[left] - scores[right]), kind='stable')
    exact = {}
    best = None
    for pair in ranked[:rules.exact_pairs]:
        a, b = int(left[pair]), int(right[pair])
        for index in (a, b):
            if index not in exact:
                exact[index] = mean_pairwise_transport(hist[index], cost)
        gap = abs(exact[a] - exact[b])
        if best is None or gap > audit['best_gap']:
            best = (a, b) if exact[a] <= exact[b] else (b, a)
            audit['best_gap'] = float(gap)
        audit['exact_pairs_checked'] += 1
    if audit['best_gap'] <= 0 or audit['best_gap'] < audit['required_gap']:
        return None, audit
    low, high = best
    audit.update(mean_tv_gap=float(abs(tv[high] - tv[low])),
                 tv_profile_mae=float(np.mean(np.abs(profiles[high] - profiles[low]))),
                 entropy_profile_mae=float(np.mean(np.abs(entropy[high] - entropy[low]))))
    return (candidates[low], candidates[high]), audit


def materialize_counts(labels, counts, seed):
    """Realize integer counts; use the same randomized bin queues for each arm."""
    rng = np.random.default_rng(seed)
    groups = [[] for _ in counts]
    for b in range(counts.shape[1]):
        queue = rng.permutation(np.flatnonzero(labels == b))
        if len(queue) != counts[:, b].sum():
            raise ValueError('allocation column total does not match the training pool')
        for group, indices in zip(groups, np.split(queue, np.cumsum(counts[:, b])[:-1])):
            group.extend(indices.tolist())
    return [rng.permutation(np.array(group, dtype=np.int64)) for group in groups]


def sampled_w1(fields, groups, seed, cap=32):
    """Equal-mass sample matching on at most cap fields per client.

    Use one draw per client and a scale from the pooled training set. The score
    is a finite-subsample diagnostic, not the exact W1 between full client pools.
    """
    rng = np.random.default_rng(seed)
    fields = fields.reshape(len(fields), -1)
    pooled = fields[rng.choice(len(fields), min(len(fields), 256), replace=False)]
    distances = pairwise_euclidean(pooled)
    scale = distances[np.triu_indices(len(pooled), 1)].mean()
    if scale <= 1e-12:
        return 0.0
    size = min(cap, *(len(indices) for indices in groups))
    draws = [rng.choice(indices, size, replace=False) for indices in groups]
    costs = pairwise_euclidean(fields[np.concatenate(draws)])
    values = []
    for i in range(len(draws)):
        for j in range(i + 1, len(draws)):
            block = costs[i*size:(i+1)*size, j*size:(j+1)*size]
            a, b = linear_sum_assignment(block)
            values.append(block[a, b].mean())
    return float(np.mean(values) / scale)
