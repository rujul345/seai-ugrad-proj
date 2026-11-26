import itertools
import math
import random


def certify(group_a, group_b):
    """Return a two-sided significance decision and absolute Cliff's delta.

    Require both a permutation p-value of at most 0.05 and an effect
    size of at least 0.147. Tied values contribute zero to Cliff's delta.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    smaller, larger = sorted((group_a, group_b), key=len)
    n, m = len(smaller), len(larger)
    pooled = sorted(
        [(value, True) for value in smaller]
        + [(value, False) for value in larger]
    )

    # Use doubled average ranks so ties and permutation scores stay exact.
    ranks = []
    observed_sum = 0
    start = 0
    for _, ties in itertools.groupby(pooled, key=lambda item: item[0]):
        members = list(ties)
        end = start + len(members)
        rank = start + end + 1
        ranks.extend([rank] * len(members))
        observed_sum += rank * sum(in_smaller for _, in_smaller in members)
        start = end

    center = n * (n + m + 1)
    observed = abs(observed_sum - center)
    effect = observed / (n * m)
    if effect < 0.147:
        return {"different": False, "effect": effect}

    assignments = math.comb(n + m, n)
    if assignments <= 10_000:
        extreme = sum(
            abs(sum(selection) - center) >= observed
            for selection in itertools.combinations(ranks, n)
        )
        p_value = extreme / assignments
    else:
        draws = 9_999
        extreme = sum(
            abs(sum(random.sample(ranks, n)) - center) >= observed
            for _ in range(draws)
        )
        p_value = (extreme + 1) / (draws + 1)

    return {"different": p_value <= 0.05, "effect": effect}
