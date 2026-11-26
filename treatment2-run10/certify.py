from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Compare two independent groups using Cliff's delta and a permutation test."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    total = len(pooled)
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1

        # Double the average rank so ties can be handled with integer arithmetic.
        rank = start + 1 + end
        ranks.extend([rank] * (end - start))
        rank_sum_a += rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    observed = abs(rank_sum_a - size_a * (total + 1))
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # The two groups have equal absolute deviations from their expected sums.
    size = min(size_a, size_b)
    expected = size * (total + 1)
    allocations = comb(total, size)
    if allocations <= 10_000:
        extreme = sum(
            abs(sum(allocation) - expected) >= observed
            for allocation in combinations(ranks, size)
        )
        p_value = extreme / allocations
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size)) - expected) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
