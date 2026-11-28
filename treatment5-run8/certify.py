from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two samples using absolute Cliff's delta and a 95% KS test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs = sorted(group_a)
    ys = sorted(group_b)
    n = len(ys)
    imbalance = sum(
        bisect_left(ys, x) - (n - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * n)

    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
