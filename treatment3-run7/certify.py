import random
from itertools import combinations, groupby
from math import comb


def certify(group_a, group_b):
    """Compare two independent groups using absolute Cliff's delta and a
    two-sided rank permutation test.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total_size = size_a + size_b
    pooled = sorted(
        [(value, True) for value in group_a]
        + [(value, False) for value in group_b]
    )

    # Double the midranks so tied observations can use integer arithmetic.
    doubled_ranks = []
    rank_sum_a = 0
    first_rank = 1
    for _, tied in groupby(pooled, key=lambda item: item[0]):
        members = list(tied)
        count = len(members)
        doubled_rank = 2 * first_rank + count - 1
        doubled_ranks.extend([doubled_rank] * count)
        rank_sum_a += doubled_rank * sum(in_a for _, in_a in members)
        first_rank += count

    expected_rank_sum = size_a * (total_size + 1)
    observed = abs(rank_sum_a - expected_rank_sum)
    effect = observed / (size_a * size_b)

    # Require at least the conventional small Cliff's delta effect size.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, every assignment of ranks to groups is equally likely.
    permutation_count = comb(total_size, size_a)
    if permutation_count <= 10_000:
        extreme = sum(
            abs(sum(ranks) - expected_rank_sum) >= observed
            for ranks in combinations(doubled_ranks, size_a)
        )
        p_value = extreme / permutation_count
    else:
        draws = 9_999
        extreme = 0
        for _ in range(draws):
            rank_sum = sum(random.sample(doubled_ranks, size_a))
            extreme += abs(rank_sum - expected_rank_sum) >= observed
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
