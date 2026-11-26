from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group for permutation sums. The absolute effect is
    # symmetric, so swapping the groups leaves the result unchanged.
    if size_a > size_b:
        group_a, group_b = group_b, group_a
        size_a, size_b = size_b, size_a

    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    total = len(pooled)
    ranks = []
    observed = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1

        # Double and center the average rank so ties stay exact integers.
        rank = start + end - total
        for index in range(start, end):
            ranks.append(rank)
            if pooled[index][1]:
                observed += rank
        start = end

    observed = abs(observed)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Compare the observed rank sum with both tails of the null distribution.
    assignments = comb(total, size_a)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(sample)) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        trials = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a))) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
