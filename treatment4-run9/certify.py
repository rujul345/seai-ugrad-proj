import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided difference decision and absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    size = size_a + size_b
    values = group_a + group_b
    order = sorted(range(size), key=values.__getitem__)

    # Double the average ranks so ties and test statistics use integers.
    ranks = [0] * size
    start = 0
    while start < size:
        end = start + 1
        while end < size and values[order[end]] == values[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    center = size_a * (size + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require at least a small effect as well as statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = comb(size, size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(selected) - center) >= observed
            for selected in combinations(ranks, size_a)
        )
    else:
        # Include the observed assignment in the Monte Carlo p-value.
        assignments = 10_000
        extreme = 1
        for _ in range(assignments - 1):
            selected = random.sample(ranks, size_a)
            extreme += abs(sum(selected) - center) >= observed

    return {"different": 20 * extreme <= assignments, "effect": effect}
