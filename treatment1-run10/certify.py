from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return a practical and statistical difference flag and absolute Cliff's delta."""
    if len(group_a) < 1 or len(group_b) < 1:
        return {"different": False, "effect": 0.0}

    n_a, n_b = len(group_a), len(group_b)
    total = n_a + n_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Assign doubled midranks so ties and permutation comparisons use integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + 1 + end
        ranks.extend([rank] * (end - start))
        rank_sum_a += rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    observed = abs(rank_sum_a - n_a * (total + 1))
    effect = observed / (n_a * n_b)

    # Require at least a small effect before testing for statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Swapping the groups preserves the absolute deviation from the null mean.
    size = min(n_a, n_b)
    null_center = size * (total + 1)
    assignments = comb(total, size)
    if assignments <= 20_000:
        extreme = sum(
            abs(sum(selected) - null_center) >= observed
            for selected in combinations(ranks, size)
        )
        p_value = extreme / assignments
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size)) - null_center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
