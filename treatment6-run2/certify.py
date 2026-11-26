from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two groups using absolute Cliff's delta and a two-sided KS test."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs = sorted(group_a)
    ys = sorted(group_b)

    # Tied pairs contribute zero to Cliff's delta.
    imbalance = sum(
        bisect_left(ys, x) - (len(ys) - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * len(ys))

    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
