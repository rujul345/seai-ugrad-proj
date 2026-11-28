from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return a two-sided difference decision and absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    a, b = sorted(group_a), sorted(group_b)
    imbalance = sum(
        bisect_left(b, value) - (len(b) - bisect_right(b, value))
        for value in a
    )
    effect = abs(imbalance) / (len(a) * len(b))

    # Require both a meaningful rank effect and a significant KS result.
    different = effect > 0.197 and not ezr.ks(a, b)
    return {"different": different, "effect": effect}
