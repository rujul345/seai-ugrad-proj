from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group so each permutation needs fewer rank lookups.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    values = group_a + group_b
    total = len(values)
    order = sorted(range(total), key=values.__getitem__)
    ranks = [0] * total

    # Double the average ranks of tied values to keep comparisons exact.
    start = 0
    while start < total:
        end = start + 1
        while end < total and values[order[end]] == values[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    center = size_a * (total + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require at least a small effect as well as statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    partitions = comb(total, size_a)
    trials = 10_000
    if partitions <= trials:
        extreme = sum(
            abs(sum(selected) - center) >= observed
            for selected in combinations(ranks, size_a)
        )
        p_value = extreme / partitions
    else:
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
