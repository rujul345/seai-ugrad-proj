import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return whether the groups differ and the absolute Cliff's delta."""
    size_a, size_b = len(group_a), len(group_b)
    if not size_a or not size_b:
        return {"different": False, "effect": 0.0}

    # Use doubled ranks so tied observations and tail comparisons stay exact.
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    size = len(pooled)
    ranks = []
    rank_sum_a = 0
    start = 0
    while start < size:
        end = start + 1
        while end < size and pooled[end][0] == pooled[start][0]:
            end += 1
        doubled_rank = start + end + 1
        ranks.extend([doubled_rank] * (end - start))
        rank_sum_a += doubled_rank * sum(
            pooled[index][1] for index in range(start, end)
        )
        start = end

    observed = abs(rank_sum_a - size_a * (size + 1))
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Test the rank gap under random reassignment of the group labels.
    sample_size = min(size_a, size_b)
    expected = sample_size * (size + 1)
    assignment_count = comb(size, sample_size)
    if assignment_count <= 10000:
        extreme = sum(
            abs(sum(sample) - expected) >= observed
            for sample in combinations(ranks, sample_size)
        )
        p_value = extreme / assignment_count
    else:
        trials = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, sample_size)) - expected) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
