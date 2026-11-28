from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return an absolute Cliff's delta and a two-sided significance decision."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a, size_b = len(group_a), len(group_b)
    pooled = group_a + group_b
    order = sorted(range(len(pooled)), key=pooled.__getitem__)

    # Use doubled ranks so tied observations can share an exact midrank.
    ranks = [0] * len(pooled)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and pooled[order[end]] == pooled[order[start]]:
            end += 1
        doubled_midrank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = doubled_midrank
        start = end

    center = size_a * (len(pooled) + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require both a minimum effect size and evidence against random grouping.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = comb(len(pooled), size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(subset) - center) >= observed
            for subset in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
