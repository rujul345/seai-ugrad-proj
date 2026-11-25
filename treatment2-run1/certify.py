import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided significance decision and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the average ranks so that ties and test statistics use integers.
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < len(pooled):
        end = start + 1
        while end < len(pooled) and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        rank_sum_a += rank * sum(in_a for _, in_a in pooled[start:end])
        start = end

    expected = size_a * (len(pooled) + 1)
    observed = abs(rank_sum_a - expected)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, every assignment of pooled observations to groups
    # of the original sizes is equally likely.
    assignments = comb(len(ranks), size_a)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(sample) - expected) >= observed
            for sample in combinations(ranks, size_a)
        )
        p_value = extreme / assignments
    else:
        draws = 4999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - expected) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
