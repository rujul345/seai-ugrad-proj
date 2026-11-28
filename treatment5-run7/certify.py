from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Report a meaningful difference and the absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    a = sorted(group_a)
    b = sorted(group_b)
    imbalance = sum(
        bisect_left(b, value) + bisect_right(b, value) - len(b)
        for value in a
    )
    effect = abs(imbalance) / (len(a) * len(b))

    # Require both a practical effect and a significant two-sided KS result.
    different = effect > 0.197 and not ezr.ks(a, b)
    return {"different": different, "effect": effect}
