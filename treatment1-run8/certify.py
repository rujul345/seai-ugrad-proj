from itertools import combinations
from math import comb
from random import sample


def certify(group_a, group_b):
    """Return the absolute Cliff's delta and a two-sided permutation decision."""
    size_a = len(group_a)
    size_b = len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    if size_a > size_b:
        group_a, group_b = group_b, group_a
        size_a, size_b = size_b, size_a

    pooled = list(group_a) + list(group_b)
    order = sorted(range(len(pooled)), key=pooled.__getitem__)

    # Double the average ranks so ties and permutation comparisons are exact.
    ranks = [0] * len(pooled)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and pooled[order[end]] == pooled[order[start]]:
            end += 1
        for position in range(start, end):
            ranks[order[position]] = start + end + 1
        start = end

    center = size_a * (len(pooled) + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require at least a small effect as well as significance at 5%.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = comb(len(pooled), size_a)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(rank_group) - center) >= observed
            for rank_group in combinations(ranks, size_a)
        )
        different = 20 * extreme <= assignments
    else:
        trials = 9_999
        # Count the observed assignment alongside the random permutations.
        extreme = 1
        for _ in range(trials):
            rank_sum = sum(sample(ranks, size_a))
            if abs(rank_sum - center) >= observed:
                extreme += 1
        different = 20 * extreme <= trials + 1

    return {"different": different, "effect": effect}
