from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two samples using absolute Cliff's delta and a 95% KS test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    n, m = len(xs), len(ys)
    imbalance = sum(
        bisect_left(ys, value) - (m - bisect_right(ys, value))
        for value in xs
    )
    effect = abs(imbalance) / (n * m)

    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
