from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Report whether the groups differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    total = len(pooled)
    ranks = [0] * total
    observed_sum = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        # Double the average rank to keep ties and comparisons exact.
        doubled_rank = start + end + 1
        for index in range(start, end):
            ranks[index] = doubled_rank
            if pooled[index][1]:
                observed_sum += doubled_rank
        start = end

    center = size_a * (total + 1)
    observed_gap = abs(observed_sum - center)
    effect = observed_gap / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Compare the observed rank gap with gaps under exchangeable labels.
    assignments = comb(total, size_a)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(sample) - center) >= observed_gap
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 4999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - center) >= observed_gap
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
