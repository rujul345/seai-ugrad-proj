from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return a two-sided difference decision and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    size_a = len(group_a)
    size_b = len(group_b)
    pairs = size_a * size_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Use doubled average ranks so tied values and test statistics stay exact.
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

    total = len(ranks)
    observed = abs(rank_sum_a - size_a * (total + 1))
    effect = observed / pairs
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, group labels are exchangeable. Complementary splits
    # give the same absolute statistic, so permute the smaller group.
    size = min(size_a, size_b)
    center = size * (total + 1)
    splits = comb(total, size)
    if splits <= 10_000:
        extreme = sum(
            abs(sum(split) - center) >= observed
            for split in combinations(ranks, size)
        )
        p_value = extreme / splits
    else:
        draws = 4_999
        extreme = sum(
            abs(sum(sample(ranks, size)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
