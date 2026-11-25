from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return whether two groups differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Rank the pooled values, giving ties the same average rank.
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    doubled_ranks = []
    observed_sum = 0
    start = 0
    while start < len(pooled):
        end = start + 1
        while end < len(pooled) and pooled[end][0] == pooled[start][0]:
            end += 1
        doubled_rank = start + 1 + end
        for index in range(start, end):
            doubled_ranks.append(doubled_rank)
            if pooled[index][1]:
                observed_sum += doubled_rank
        start = end

    size_a = len(group_a)
    size_b = len(group_b)
    total = size_a + size_b
    observed_distance = abs(observed_sum - size_a * (total + 1))
    effect = observed_distance / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Either group's rank sum gives the same two-sided test statistic.
    sample_size = min(size_a, size_b)
    expected_sum = sample_size * (total + 1)
    assignments = comb(total, sample_size)

    if assignments <= 10_000:
        extreme = sum(
            abs(sum(ranks) - expected_sum) >= observed_distance
            for ranks in combinations(doubled_ranks, sample_size)
        )
        p_value = extreme / assignments
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(sample(doubled_ranks, sample_size)) - expected_sum)
            >= observed_distance
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
