import itertools
import math
import random


def certify(group_a, group_b):
    """Return whether two samples differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    pooled = [(value, True) for value in group_a]
    pooled.extend((value, False) for value in group_b)
    pooled.sort(key=lambda item: item[0])

    # Double the average ranks so ties can be handled with integer arithmetic.
    ranks = []
    rank_sum = 0
    start = 0
    while start < len(pooled):
        end = start + 1
        while end < len(pooled) and pooled[end][0] == pooled[start][0]:
            end += 1
        rank = start + end + 1
        ranks.extend([rank] * (end - start))
        rank_sum += rank * sum(pooled[index][1] for index in range(start, end))
        start = end

    center = size_a * (len(pooled) + 1)
    observed = abs(rank_sum - center)
    effect = observed / (size_a * size_b)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Use a two-sided permutation test on the rank sum.
    assignment_count = math.comb(len(ranks), size_a)
    if assignment_count <= 10000:
        extreme = sum(
            abs(sum(assignment) - center) >= observed
            for assignment in itertools.combinations(ranks, size_a)
        )
        p_value = extreme / assignment_count
    else:
        trials = 9999
        extreme = sum(
            abs(sum(random.sample(ranks, size_a)) - center) >= observed
            for _ in range(trials)
        )
        p_value = (extreme + 1) / (trials + 1)

    return {"different": p_value <= 0.05, "effect": effect}
