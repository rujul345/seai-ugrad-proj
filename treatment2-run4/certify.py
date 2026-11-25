from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    if size_a > size_b:
        group_a, group_b = group_b, group_a
        size_a, size_b = size_b, size_a

    pooled = group_a + group_b
    total = len(pooled)
    order = sorted(range(total), key=pooled.__getitem__)

    # Store twice the average rank for each tied value so comparisons are exact.
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[order[end]] == pooled[order[start]]:
            end += 1
        doubled_rank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = doubled_rank
        start = end

    center = size_a * (total + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require at least a small effect as well as significance at the 5% level.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = comb(total, size_a)
    if allocations <= 10000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / allocations
    else:
        draws = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
