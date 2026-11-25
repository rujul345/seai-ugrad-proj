import math
import random
from itertools import combinations


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a permutation test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    if len(group_a) > len(group_b):
        group_a, group_b = group_b, group_a

    size_a = len(group_a)
    size_b = len(group_b)
    total_size = size_a + size_b
    values = group_a + group_b
    order = sorted(range(total_size), key=values.__getitem__)

    # Double the average ranks so ties and test statistics use exact integers.
    ranks = [0] * total_size
    start = 0
    while start < total_size:
        end = start + 1
        while end < total_size and values[order[end]] == values[order[start]]:
            end += 1
        doubled_rank = start + end + 1
        for position in range(start, end):
            ranks[order[position]] = doubled_rank
        start = end

    center = size_a * (total_size + 1)
    observed = abs(sum(ranks[:size_a]) - center)
    effect = observed / (size_a * size_b)

    # Require at least a small effect by the usual Cliff's delta convention.
    if effect < 0.147:
        return {"different": False, "effect": effect}

    # Under the null, either group's labels can be assigned to the pooled
    # observations. Count assignments at least as extreme in either direction.
    assignment_count = math.comb(total_size, size_a)
    if assignment_count <= 10_000:
        extreme = sum(
            abs(sum(assignment) - center) >= observed
            for assignment in combinations(ranks, size_a)
        )
        different = 20 * extreme <= assignment_count
    else:
        trials = 9_999
        # Include the observed assignment in the Monte Carlo p-value.
        extreme = 1
        for _ in range(trials):
            assignment = random.sample(ranks, size_a)
            if abs(sum(assignment) - center) >= observed:
                extreme += 1
        different = 20 * extreme <= trials + 1

    return {"different": different, "effect": effect}
