"""Training-only matching on exact, equal-mass empirical input W1."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .matched_geometry import (_exchange, _packed, _sliced_scores, hist_profiles,
                               materialize_counts)
from .partitioning import mean_pairwise_transport, pairwise_euclidean


def normalized_input_cost(fields):
    fields = np.asarray(fields)
    dist = pairwise_euclidean(fields.reshape(len(fields), -1))
    scale = dist[np.triu_indices(len(dist), 1)].mean()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Input matching needs finite, nonconstant training inputs')
    return dist / scale


def input_profile(cost, groups):
    """Client identities are exchangeable; retain all sorted pair distances."""
    if len(groups) < 2 or len(set(map(len, groups))) != 1 or not len(groups[0]):
        raise ValueError('Exact assignment W1 requires equal positive client capacities')
    distances = []
    for i, a in enumerate(groups):
        for b in groups[i+1:]:
            block = cost[np.ix_(a, b)]
            r, c = linear_sum_assignment(block)
            distances.append(block[r, c].mean())
    return np.sort(distances)


def find_input_matched(iid_counts, labels, centers, solution_cost, xcost, search_seed,
                       queue_seed, rules, mean_tol, profile_tol):
    """Gate on skew and input geometry BEFORE ranking by output separation."""
    rng = np.random.default_rng(search_seed)
    rows, cols = iid_counts.sum(1), iid_counts.sum(0)
    candidates, seen = [], set()
    for chain in range((rules.candidates + 11) // 12):
        c = iid_counts.copy() if chain % 3 == 2 else _packed(cols, rows, rng)
        for pos in range(12):
            if pos:
                for _ in range(rng.integers(2, 18)):
                    _exchange(c, rng)
            token = c.tobytes()
            if token not in seen:
                seen.add(token)
                candidates.append(c.copy())
            if len(candidates) == rules.candidates:
                break
        if len(candidates) == rules.candidates:
            break
    tv, tvp, ent = map(np.asarray, zip(*(hist_profiles(c) for c in candidates)))
    i, j = np.triu_indices(len(candidates), 1)
    keep = (np.minimum(tv[i], tv[j]) >= rules.min_tv) & (abs(tv[i]-tv[j]) <= rules.tv_tolerance)
    i, j = i[keep], j[keep]
    def mae(profiles, left, right):
        # Bound peak memory for large user-specified search budgets.
        out = np.empty(len(left))
        for start in range(0, len(left), 4096):
            s = slice(start, start+4096)
            out[s] = abs(profiles[left[s]] - profiles[right[s]]).mean(axis=1)
        return out
    keep = ((mae(tvp, i, j) <= rules.tv_profile_tolerance) &
            (mae(ent, i, j) <= rules.entropy_tolerance))
    i, j = i[keep], j[keep]
    threshold = float(solution_cost.max() * rules.min_gap_fraction)
    audit = dict(n_candidates=len(candidates), n_skew_matched_pairs=len(i),
                 n_input_matched_pairs=0, exact_pairs_checked=0, best_gap=None,
                 required_gap=threshold, min_input_mean_gap=None)
    if not len(i):
        return None, dict(audit, reason='no skew-matched pair')
    used = np.unique(np.concatenate((i, j)))
    profiles = np.full_like(tvp, np.nan)
    for n, idx in enumerate(used, 1):
        groups = materialize_counts(labels, candidates[idx], queue_seed)
        profiles[idx] = input_profile(xcost, groups)
        if n % 100 == 0 or n == len(used):
            print(f'Input W1: {n}/{len(used)} candidate partitions', flush=True)
    means = profiles.mean(axis=1)
    gaps = abs(means[i] - means[j])
    audit['min_input_mean_gap'] = float(gaps.min())
    keep = (gaps <= mean_tol) & (mae(profiles, i, j) <= profile_tol)
    i, j = i[keep], j[keep]
    audit['n_input_matched_pairs'] = len(i)
    if not len(i):
        return None, dict(audit, reason='input balance failed')
    hist = np.asarray(candidates) / rows[None, :, None]
    scores = _sliced_scores(hist, centers)
    order = np.argsort(-abs(scores[i]-scores[j]), kind='stable')[:rules.exact_pairs]
    exact, best = {}, None
    for ix in order:
        a, b = int(i[ix]), int(j[ix])
        for key in (a, b):
            if key not in exact:
                exact[key] = mean_pairwise_transport(hist[key], solution_cost)
        gap = abs(exact[a]-exact[b])
        audit['exact_pairs_checked'] += 1
        if best is None or gap > audit['best_gap']:
            best = (a, b) if exact[a] < exact[b] else (b, a)
            audit['best_gap'] = float(gap)
    a, b = best
    audit.update(input_mean_gap=float(abs(means[a]-means[b])),
                 input_profile_mae=float(abs(profiles[a]-profiles[b]).mean()),
                 mean_tv_gap=float(abs(tv[a]-tv[b])),
                 tv_profile_mae=float(abs(tvp[a]-tvp[b]).mean()),
                 entropy_profile_mae=float(abs(ent[a]-ent[b]).mean()))
    if audit['best_gap'] <= 0 or audit['best_gap'] < threshold:
        return None, dict(audit, reason='insufficient solution separation among checked pairs')
    return (candidates[a], candidates[b]), dict(audit, reason='accepted')
