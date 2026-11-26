import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided comparison and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group for permutation sampling.
    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    ordered = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    total = len(ordered)

    # Double the midranks so tied values and tail comparisons use integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and ordered[end][0] == ordered[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        rank_sum_a += rank * sum(in_a for _, in_a in ordered[start:end])
        start = end

    expected_rank_sum = size_a * (total + 1)
    observed = abs(rank_sum_a - expected_rank_sum)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Compare with the null distribution obtained by shuffling group labels.
    assignments = comb(total, size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(sample) - expected_rank_sum) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - expected_rank_sum)
            >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
