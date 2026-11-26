import random
from itertools import combinations
from math import comb


def certify(group_a, group_b):
    """Return a two-sided difference decision and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    size_a, size_b = len(group_a), len(group_b)
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )
    total = size_a + size_b
    sample_size = min(size_a, size_b)
    select_a = size_a <= size_b

    # Double the average ranks so tied ranks and permutation comparisons
    # can be handled with integer arithmetic.
    ranks = []
    observed_sum = 0
    start = 0
    while start < total:
        end = start + 1
        while end < total and pooled[end][0] == pooled[start][0]:
            end += 1
        doubled_rank = start + 1 + end
        ranks.extend([doubled_rank] * (end - start))
        observed_sum += doubled_rank * sum(
            belongs_to_a == select_a for _, belongs_to_a in pooled[start:end]
        )
        start = end

    center = sample_size * (total + 1)
    observed_distance = abs(observed_sum - center)
    effect = observed_distance / (size_a * size_b)

    # Require at least a small effect as well as statistical significance.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    permutation_count = comb(total, sample_size)
    if permutation_count <= 10_000:
        extreme = sum(
            abs(sum(sample) - center) >= observed_distance
            for sample in combinations(ranks, sample_size)
        )
        p_value = extreme / permutation_count
    else:
        trials = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, sample_size)) - center)
            >= observed_distance
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
