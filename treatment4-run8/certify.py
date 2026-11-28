from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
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

    # Double the ranks so tied observations can share an integer rank.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        for index in range(start, end):
            ranks.append(rank)
            if pooled[index][1]:
                rank_sum_a += rank
        start = end

    expected = size_a * (total + 1)
    observed = abs(rank_sum_a - expected)
    effect = observed / (size_a * size_b)

    # Require at least a small effect and two-sided significance at 5%.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = comb(total, size_a)
    if allocations <= 10_000:
        extreme = sum(
            abs(sum(sample) - expected) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / allocations
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - expected) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
