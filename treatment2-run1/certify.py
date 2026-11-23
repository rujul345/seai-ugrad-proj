import itertools
import math
import random


def certify(group_a, group_b):
    """Return whether two groups differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a, size_b = len(group_a), len(group_b)
    total = size_a + size_b
    ordered = sorted(enumerate(group_a + group_b), key=lambda item: item[1])

    # Double the average ranks so ties can be handled using integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and ordered[end][1] == ordered[start][1]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        rank_sum_a += rank * sum(
            index < size_a for index, _ in ordered[start:end]
        )
        start = end

    expected = size_a * (total + 1)
    observed = abs(rank_sum_a - expected)
    effect = observed / (size_a * size_b)

    # Require at least the conventional small effect for Cliff's delta.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Test both directions by comparing absolute rank-sum deviations.
    partitions = math.comb(total, size_a)
    if partitions <= 10_000:
        extreme = sum(
            abs(sum(subset) - expected) >= observed
            for subset in itertools.combinations(ranks, size_a)
        )
        p_value = extreme / partitions
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - expected) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}