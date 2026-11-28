import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group for the rank sum to reduce permutation work.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size = len(group_a)
    other_size = len(group_b)
    pooled = group_a + group_b
    total = len(pooled)
    order = sorted(range(total), key=pooled.__getitem__)

    # Assign doubled midranks so tied values and test statistics stay exact.
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[order[end]] == pooled[order[start]]:
            end += 1
        midrank = start + end + 1
        for index in range(start, end):
            ranks[order[index]] = midrank
        start = end

    expected = size * (total + 1)
    observed = abs(sum(ranks[:size]) - expected)
    effect = observed / (size * other_size)

    # Require at least a small effect as well as statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = comb(total, size)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(selected) - expected) >= observed
            for selected in combinations(ranks, size)
        )
        p_value = extreme / assignments
    else:
        draws = 3999
        extreme = 0
        for _ in range(draws):
            selected = random.sample(ranks, size)
            if abs(sum(selected) - expected) >= observed:
                extreme += 1
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
