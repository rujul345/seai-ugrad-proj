import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return the absolute Cliff's delta and whether it clears both tests."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    # Use doubled average ranks so ties and permutation comparisons are exact.
    pooled = group_a + group_b
    order = sorted(range(len(pooled)), key=pooled.__getitem__)
    ranks = [0] * len(pooled)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and pooled[order[end]] == pooled[order[start]]:
            end += 1
        doubled_rank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = doubled_rank
        start = end

    # Under exchangeable labels, either group's rank sum is centered here.
    # Using the smaller group reduces the work per permutation.
    size = min(size_a, size_b)
    observed_ranks = ranks[:size_a] if size_a <= size_b else ranks[size_a:]
    center = size * (len(pooled) + 1)
    observed = abs(sum(observed_ranks) - center)
    effect = observed / (size_a * size_b)

    # Require at least the conventional small effect for Cliff's delta.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Two-sided permutation test. Equal statistics count as extreme.
    permutations = comb(len(pooled), size)
    if permutations <= 5000:
        extreme = sum(
            abs(sum(sample) - center) >= observed
            for sample in combinations(ranks, size)
        )
        p_value = extreme / permutations
    else:
        draws = 4999
        extreme = sum(
            abs(sum(random.sample(ranks, size)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
