from itertools import combinations
from math import comb
import random


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test.

    Report a difference when delta is at least 0.147 and the two-sided
    permutation p-value is at most 0.05.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    # Use the smaller group for sampling, with stable ordering on ties.
    a, b = sorted((sorted(group_a), sorted(group_b)), key=lambda x: (len(x), x))
    n_a, n_b = len(a), len(b)
    pooled = sorted((value, label) for label, group in enumerate((a, b))
                    for value in group)

    # Doubled midranks give ties equal weight and keep the test statistic exact.
    ranks = []
    rank_sum = 0
    start = 0
    while start < len(pooled):
        end = start + 1
        while end < len(pooled) and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        rank_sum += rank * sum(label == 0 for _, label in pooled[start:end])
        start = end

    center = n_a * (len(pooled) + 1)
    observed = abs(rank_sum - center)
    effect = observed / (n_a * n_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Enumerate small samples exactly and estimate larger tails by resampling.
    total = comb(len(ranks), n_a)
    if total <= 10_000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in combinations(ranks, n_a)
        )
        p_value = extreme / total
    else:
        draws = 10_000
        extreme = sum(
            abs(sum(random.sample(ranks, n_a)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
