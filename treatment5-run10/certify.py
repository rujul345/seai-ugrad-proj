from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two groups and report absolute Cliff's delta as the effect."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs = sorted(group_a)
    ys = sorted(group_b)
    n = len(ys)

    # Count cross-group wins minus losses. Ties contribute zero.
    imbalance = sum(
        bisect_left(ys, x) - (n - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * n)

    # Require both a meaningful rank effect and a significant KS result.
    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
