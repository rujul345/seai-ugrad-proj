from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group to keep each permutation inexpensive.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a, size_b = len(group_a), len(group_b)
    total = size_a + size_b
    ordered = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the midranks so ties and tail comparisons use exact integers.
    ranks = []
    observed_sum = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and ordered[end][0] == ordered[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        observed_sum += rank * sum(in_group_a for _, in_group_a in ordered[start:end])
        start = end

    center = size_a * (total + 1)
    observed = abs(observed_sum - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Require both a non-negligible effect and two-sided significance at 5%.
    assignments = comb(total, size_a)
    if assignments <= 20000:
        extreme = sum(
            abs(sum(subset) - center) >= observed
            for subset in combinations(ranks, size_a)
        )
        different = 20 * extreme <= assignments
    else:
        draws = 9999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed
            for _ in range(draws)
        )
        different = 20 * (extreme + 1) <= draws + 1

    return {"different": different, "effect": effect}
