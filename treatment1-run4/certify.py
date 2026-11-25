from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return a two-sided significance decision and absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b

    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Use doubled midranks so ties and permutation comparisons are exact.
    ranks = []
    observed_sum = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        observed_sum += rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    center = size_a * (total + 1)
    observed_distance = abs(observed_sum - center)
    effect = observed_distance / (size_a * size_b)

    # Require at least a small effect as well as significance at the 5% level.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = comb(total, size_a)
    if allocations <= 10_000:
        extreme = sum(
            abs(sum(selected) - center) >= observed_distance
            for selected in combinations(ranks, size_a)
        )
        p_value = extreme / allocations
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed_distance
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
