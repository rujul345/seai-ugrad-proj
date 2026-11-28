from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return the absolute Cliff's delta and whether the groups differ.

    A difference must exceed the default Cliff's delta threshold and
    pass ezr's two-sample Kolmogorov–Smirnov test at the 5% level.
    """
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    # Tied pairs contribute zero.
    imbalance = sum(
        bisect_left(ys, x) - (len(ys) - bisect_right(ys, x))
        for x in xs
    )
    effect = abs(imbalance) / (len(xs) * len(ys))
    different = not ezr.cliffs(xs, ys) and not ezr.ks(xs, ys)
    return {"different": different, "effect": effect}
