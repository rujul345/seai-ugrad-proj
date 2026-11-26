from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Compare two groups and report the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    sorted_b = sorted(group_b)
    imbalance = 0
    for value in group_a:
        smaller = bisect_left(sorted_b, value)
        larger = len(sorted_b) - bisect_right(sorted_b, value)
        imbalance += smaller - larger

    effect = abs(imbalance) / (len(group_a) * len(group_b))
    return {"different": not ezr.same(group_a, group_b), "effect": effect}
