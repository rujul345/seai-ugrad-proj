from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Report whether both thresholds are met and give absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    n, m = len(xs), len(ys)
    imbalance = sum(
        bisect_left(ys, x) - (m - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (n * m)

    return {"different": effect > 0.197 and not ezr.ks(xs, ys), "effect": effect}
