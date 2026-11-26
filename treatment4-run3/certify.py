import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return whether two groups differ meaningfully and their absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group for permutation sampling.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b
    values = list(group_a) + list(group_b)
    order = sorted(range(total), key=values.__getitem__)

    # Ties share a rank. Doubling ranks keeps all comparisons exact.
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and values[order[end]] == values[order[start]]:
            end += 1
        for index in range(start, end):
            ranks[order[index]] = start + end + 1
        start = end

    center = size_a * (total + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Test both directions using the permutation distribution of the rank sum.
    assignments = comb(total, size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(selected) - center) >= observed
            for selected in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
