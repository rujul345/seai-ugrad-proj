from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return statistical significance and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs = sorted(group_a)
    ys = sorted(group_b)
    n, m = len(xs), len(ys)

    # Tied pairs contribute zero to Cliff's delta.
    imbalance = sum(
        bisect_left(ys, x) - (m - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (n * m)

    # Require both a meaningful effect and significance at the 95% level.
    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
