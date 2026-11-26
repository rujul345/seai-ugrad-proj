import random
from bisect import bisect_left, bisect_right
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided significance decision and absolute Cliff's delta."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group to limit the work per permutation.
    if size_a > size_b:
        group_a, group_b = group_b, group_a
        size_a, size_b = size_b, size_a

    pooled = sorted([*group_a, *group_b])
    total = len(pooled)

    # Twice the centered midrank gives ties equal weight and keeps sums exact.
    rank_by_value = {
        value: bisect_left(pooled, value) + bisect_right(pooled, value) - total
        for value in set(pooled)
    }
    observed = abs(sum(rank_by_value[value] for value in group_a))
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    ranks = [rank_by_value[value] for value in pooled]
    assignment_count = comb(total, size_a)
    if assignment_count <= 10_000:
        extreme = sum(
            abs(sum(assignment)) >= observed
            for assignment in combinations(ranks, size_a)
        )
        p_value = extreme / assignment_count
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a))) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
