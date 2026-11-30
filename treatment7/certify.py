# T7's compare_groups only splits one table by age, so use its rule directly.
THRESHOLD = 0.05


def certify(group_a, group_b):
    gap = sum(group_a) / len(group_a) - sum(group_b) / len(group_b)
    return {"different": bool(abs(gap) > THRESHOLD), "effect": float(gap)}
