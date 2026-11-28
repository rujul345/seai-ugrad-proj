from bisect import bisect_left, bisect_right

import ezr


def certify(group_a, group_b):
    """Return a two-sided difference decision and absolute Cliff's delta."""
    if not group_a or not group_b:
        return {"different": False, "effect": 0.0}

    xs, ys = sorted(group_a), sorted(group_b)
    wins = losses = 0
    for value in xs:
        wins += bisect_left(ys, value)
        losses += len(ys) - bisect_right(ys, value)

    effect = abs(wins - losses) / (len(xs) * len(ys))
    return {
        "different": effect > 0.197 and not ezr.ks(xs, ys),
        "effect": effect,
    }
