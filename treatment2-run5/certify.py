from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return an absolute Cliff's delta and a two-sided significance decision."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    pooled = sorted(
        [(value, 0) for value in group_a] + [(value, 1) for value in group_b]
    )
    total = len(pooled)
    doubled_ranks = []
    rank_sum_a = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        # Tied values share their average rank. Doubling keeps ranks integral.
        rank = start + end + 1
        doubled_ranks.extend([rank] * (end - start))
        for index in range(start, end):
            if pooled[index][1] == 0:
                rank_sum_a += rank
        start = end

    observed = abs(rank_sum_a - size_a * (total + 1))
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, group labels are exchangeable. Sampling the smaller
    # group gives the same absolute rank-sum deviation as its complement.
    size = min(size_a, size_b)
    center = size * (total + 1)
    assignments = comb(total, size)
    if assignments <= 10000:
        extreme = sum(
            abs(sum(ranks) - center) >= observed
            for ranks in combinations(doubled_ranks, size)
        )
        p_value = extreme / assignments
    else:
        trials = 9999
        extreme = sum(
            abs(sum(sample(doubled_ranks, size)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
