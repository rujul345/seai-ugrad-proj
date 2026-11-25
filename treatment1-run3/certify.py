from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return a two-sided difference decision and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group to keep each permutation inexpensive.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a
    size_a, size_b = len(group_a), len(group_b)
    pooled = group_a + group_b
    total = len(pooled)

    # Double the average ranks so ties can be handled with exact integers.
    order = sorted(range(total), key=pooled.__getitem__)
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[order[end]] == pooled[order[start]]:
            end += 1
        rank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end

    center = size_a * (total + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null hypothesis, group labels are exchangeable.
    assignments = comb(total, size_a)
    if assignments <= 20_000:
        extreme = sum(
            abs(sum(selected) - center) >= observed
            for selected in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        trials = 4_999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
