from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two independent samples using Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller sample for permutation draws.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a
    size_a, size_b = len(group_a), len(group_b)
    total = size_a + size_b

    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    ranks = []
    observed = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1

        # Give tied values their average rank, doubled to keep sums integral.
        rank = start + end + 1
        for index in range(start, end):
            ranks.append(rank)
            if pooled[index][1]:
                observed += rank
        start = end

    center = size_a * (total + 1)
    distance = abs(observed - center)
    effect = distance / (size_a * size_b)

    # Require at least a small effect as well as significance at the 5% level.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = comb(total, size_a)
    if allocations <= 10000:
        extreme = sum(
            abs(sum(sample) - center) >= distance
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / allocations
    else:
        draws = 4999
        # Include the observed allocation in the Monte Carlo p-value.
        extreme = 1
        for _ in range(draws):
            rank_sum = sum(random.sample(ranks, size_a))
            extreme += abs(rank_sum - center) >= distance
        p_value = extreme / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
