import math
import random
from itertools import combinations


def certify(group_a, group_b):
    """Return whether the groups differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b
    values = group_a + group_b
    order = sorted(range(total), key=values.__getitem__)

    # Use doubled ranks so tied observations can share an exact integer rank.
    ranks = [0] * total
    start = 0
    while start < total:
        end = start + 1
        while end < total and values[order[end]] == values[order[start]]:
            end += 1
        doubled_rank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = doubled_rank
        start = end

    expected = size_a * (total + 1)
    observed = abs(sum(ranks[:size_a]) - expected)
    effect = observed / (size_a * size_b)

    # Require a small or larger effect before testing for statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Compare the observed rank difference against random group assignments.
    assignments = math.comb(total, size_a)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(sample) - expected) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        trials = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - expected) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
