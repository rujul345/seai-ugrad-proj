from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two independent samples using absolute Cliff's delta.

    Report a difference when the effect is at least 0.147 and a two-sided
    permutation test gives p <= 0.05.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b
    values = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the midranks so ties and permutation comparisons use integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and values[end][0] == values[start][0]:
            end += 1
        rank = start + end + 1
        for index in range(start, end):
            ranks.append(rank)
            if values[index][1]:
                rank_sum_a += rank
        start = end

    observed = abs(rank_sum_a - size_a * (total + 1))
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Either group's rank sum gives the same absolute test statistic.
    sample_size = min(size_a, size_b)
    center = sample_size * (total + 1)
    permutations = comb(total, sample_size)
    if permutations <= 10_000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in combinations(ranks, sample_size)
        )
    else:
        # Include the observed assignment in the Monte Carlo p-value.
        permutations = 10_000
        extreme = 1 + sum(
            abs(sum(random.sample(ranks, sample_size)) - center) >= observed
            for _ in range(permutations - 1)
        )

    return {"different": extreme * 20 <= permutations, "effect": effect}
