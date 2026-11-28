from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Check for a meaningful rank difference and return absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a, size_b = len(group_a), len(group_b)
    total = size_a + size_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the average ranks so ties and permutation comparisons stay exact.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        doubled_rank = start + end + 1
        ranks.extend([doubled_rank] * (end - start))
        rank_sum_a += doubled_rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    expected_rank_sum = size_a * (total + 1)
    observed = abs(rank_sum_a - expected_rank_sum)
    effect = observed / (size_a * size_b)

    # Require at least a small effect as well as two-sided significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = comb(total, size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(selection) - expected_rank_sum) >= observed
            for selection in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(sample(ranks, size_a)) - expected_rank_sum) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
