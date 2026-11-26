from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return the absolute Cliff's delta and whether it is meaningful.

    Require a delta of at least 0.147 and a two-sided permutation test
    p-value of at most 0.05.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group to keep each permutation inexpensive.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b
    values = [*group_a, *group_b]
    order = sorted(range(total), key=values.__getitem__)

    # Store twice the average rank so ties can be handled with integers.
    ranks = [0] * total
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
    if effect < 0.147:
        return {"different": False, "effect": effect}

    allocations = comb(total, size_a)
    if allocations <= 10_000:
        extreme = sum(
            abs(sum(group_ranks) - center) >= observed
            for group_ranks in combinations(ranks, size_a)
        )
        different = 20 * extreme <= allocations
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        # Count the observed allocation alongside the random allocations.
        different = 20 * (extreme + 1) <= trials + 1

    return {"different": different, "effect": effect}
