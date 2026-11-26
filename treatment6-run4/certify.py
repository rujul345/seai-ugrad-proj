from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return whether the groups differ and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    values_a = sorted(group_a)
    values_b = sorted(group_b)
    size_b = len(values_b)

    # Tied pairs contribute zero to Cliff's delta.
    imbalance = sum(
        bisect_left(values_b, value) + bisect_right(values_b, value) - size_b
        for value in values_a
    )
    effect = abs(imbalance) / (len(values_a) * size_b)

    # Require both a meaningful rank effect and a significant KS result.
    different = effect > 0.197 and not ezr.ks(values_a, values_b)
    return {"different": different, "effect": effect}
