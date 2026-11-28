from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return whether both tests support a difference and its absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    imbalance = 0
    for value in xs:
        below = bisect_left(ys, value)
        above = len(ys) - bisect_right(ys, value)
        imbalance += below - above

    effect = abs(imbalance) / (len(xs) * len(ys))
    different = effect > 0.197 and not ezr.ks(xs, ys)
    return {"different": different, "effect": effect}
