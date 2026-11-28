import math
import random
from itertools import combinations


def certify(group_a, group_b):
    """Compare two samples using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Either sample gives the same two-sided result. Use the smaller one
    # to reduce the work needed for each permutation.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size = len(group_a)
    total = size + len(group_b)
    pooled = group_a + group_b
    order = sorted(range(total), key=pooled.__getitem__)

    # Double the average ranks so tied observations can be handled exactly
    # with integer arithmetic.
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[order[end]] == pooled[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    expected = size * (total + 1)
    observed = abs(sum(ranks[:size]) - expected)
    effect = observed / (size * len(group_b))

    # Require a practically meaningful effect as well as statistical evidence.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = math.comb(total, size)
    if allocations <= 10000:
        extreme = sum(
            abs(sum(sample) - expected) >= observed
            for sample in combinations(ranks, size)
        )
        p_value = extreme / allocations
    else:
        trials = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, size)) - expected) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
