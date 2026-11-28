import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided significance decision and absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    n_a, n_b = len(group_a), len(group_b)
    total = n_a + n_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the average ranks so ties and permutation comparisons use integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        doubled_rank = start + 1 + end
        ranks.extend([doubled_rank] * (end - start))
        rank_sum_a += doubled_rank * sum(
            in_a for _, in_a in pooled[start:end]
        )
        start = end

    observed = abs(rank_sum_a - n_a * (total + 1))
    effect = observed / (n_a * n_b)

    # Require at least the conventional small-effect threshold for Cliff's delta.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, any assignment of the pooled observations is equally likely.
    # Either group's rank sum gives the same absolute deviation from its mean.
    size = min(n_a, n_b)
    center = size * (total + 1)
    assignments = comb(total, size)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in combinations(ranks, size)
        )
        p_value = extreme / assignments
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
