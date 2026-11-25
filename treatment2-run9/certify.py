from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group to reduce the work per permutation.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a, size_b = len(group_a), len(group_b)
    total = size_a + size_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Store twice the average rank so ties and tail comparisons use integers.
    doubled_ranks = []
    observed_sum = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        doubled_ranks.extend([rank] * (end - start))
        observed_sum += rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    center = size_a * (total + 1)
    observed = abs(observed_sum - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Count both tails, including permutations as extreme as the observation.
    assignments = comb(total, size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(ranks) - center) >= observed
            for ranks in combinations(doubled_ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 4_999
        extreme = 1  # Include the observed assignment in the estimate.
        for _ in range(draws):
            ranks = random.sample(doubled_ranks, size_a)
            extreme += abs(sum(ranks) - center) >= observed
        p_value = extreme / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
