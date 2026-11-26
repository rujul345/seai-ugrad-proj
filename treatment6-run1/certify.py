from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return the absolute Cliff's delta and whether the difference is meaningful."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    imbalance = sum(
        bisect_left(ys, x) - (len(ys) - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * len(ys))

    # Require both a meaningful rank effect and a significant KS result.
    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
