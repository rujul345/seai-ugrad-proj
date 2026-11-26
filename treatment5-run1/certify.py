from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return whether a difference is meaningful and its absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    # Count cross-group wins and losses. Ties contribute to neither count.
    imbalance = sum(
        bisect_left(ys, x) - (len(ys) - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * len(ys))
    different = effect > 0.197 and not ezr.ks(xs, ys)
    return {"different": different, "effect": effect}
