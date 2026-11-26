import math
import random
from itertools import combinations


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    size_a = len(group_a)
    size_b = len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    pooled = sorted(
        [(value, 0) for value in group_a]
        + [(value, 1) for value in group_b]
    )
    total = len(pooled)
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1

        # Double the average rank so ties can be handled with integers.
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        for index in range(start, end):
            if pooled[index][1] == 0:
                rank_sum_a += rank
        start = end

    distance = abs(rank_sum_a - size_a * (total + 1))
    effect = distance / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    sample_size = min(size_a, size_b)
    center = sample_size * (total + 1)
    allocation_count = math.comb(total, sample_size)

    if allocation_count <= 10_000:
        extreme = sum(
            abs(sum(sample) - center) >= distance
            for sample in combinations(ranks, sample_size)
        )
        p_value = extreme / allocation_count
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, sample_size)) - center) >= distance
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
