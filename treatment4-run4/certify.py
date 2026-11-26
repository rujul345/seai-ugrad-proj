from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Compare two independent groups using absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    n_a, n_b = len(group_a), len(group_b)
    pooled = list(group_a) + list(group_b)
    size = len(pooled)
    order = sorted(range(size), key=pooled.__getitem__)

    # Use doubled midranks so ties and permutation scores stay exact.
    ranks = [0] * size
    start = 0
    while start < size:
        end = start + 1
        while end < size and pooled[order[end]] == pooled[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    # The centered rank sum is the number of pairwise wins minus losses.
    observed = abs(sum(ranks[:n_a]) - n_a * (size + 1))
    effect = observed / (n_a * n_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Either group gives the same absolute statistic. Sample the smaller one.
    group_size = min(n_a, n_b)
    center = group_size * (size + 1)
    assignments = comb(size, group_size)

    if assignments <= 20_000:
        extreme = sum(
            abs(sum(selection) - center) >= observed
            for selection in combinations(ranks, group_size)
        )
        p_value = extreme / assignments
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(sample(ranks, group_size)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
