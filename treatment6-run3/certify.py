from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return whether the groups differ and their absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    a, b = sorted(group_a), sorted(group_b)
    imbalance = sum(
        bisect_left(b, value) - (len(b) - bisect_right(b, value))
        for value in a
    )
    effect = abs(imbalance) / (len(a) * len(b))
    return {
        "different": not ezr.cliffs(a, b) and not ezr.ks(a, b),
        "effect": effect,
    }
