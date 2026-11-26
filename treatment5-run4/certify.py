from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two samples using absolute Cliff's delta and the ezr KS test.

    Report a difference when the effect exceeds ezr's default threshold
    and the KS test finds a difference at its 95% cutoff.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    a = sorted(group_a)
    b = sorted(group_b)
    imbalance = sum(
        bisect_left(b, value) - (len(b) - bisect_right(b, value))
        for value in a
    )
    effect = abs(imbalance) / (len(a) * len(b))

    return {"different": effect > 0.197 and not ezr.ks(a, b), "effect": effect}
