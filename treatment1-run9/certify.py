import itertools
import math
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    pooled = group_a + group_b
    order = sorted(range(len(pooled)), key=pooled.__getitem__)

    # Use doubled midranks so ties and permutation comparisons stay exact.
    ranks = [0] * len(pooled)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and pooled[order[end]] == pooled[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    center = size_a * (len(pooled) + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Test both directions by comparing absolute deviations under relabeling.
    assignments = math.comb(len(pooled), size_a)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in itertools.combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 4999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
