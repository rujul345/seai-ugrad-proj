from math import erfc, exp, pi, sqrt

import ezr


def choose(train, candidates, budget, objective, oracle):
    """Use test drives to find an extreme on the three ezr goals."""
    if budget < 1 or not candidates:
        raise ValueError("choose requires at least one candidate and one test drive")
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")

    features = ("Clndrs", "Volume", "Model", "origin")
    goals = ("Lbs-", "Acc+", "Mpg+")
    sign = 1 if objective == "best" else -1

    def inputs(car):
        return tuple(car[name] for name in features)

    training = [(inputs(car), [car[name] for name in goals]) for car in train]
    pending = {car["car_id"]: inputs(car) for car in candidates}
    feature_table = ezr.Tbl([
        list(features),
        *([value if value is not None else "?" for value in row]
          for row in ([x for x, _ in training] or pending.values())),
    ])
    scales = [ezr.div(col) or 1.0 for col in feature_table.x[:3]]
    numeric = tuple(zip(range(3), scales, (0.25, 1.0, 1.0)))

    def distance(query, row):
        gap = sum(
            weight * ((query[i] - row[i]) / scale) ** 2
            for i, scale, weight in numeric
            if query[i] is not None and row[i] is not None
        )
        if query[3] is not None and row[3] is not None and query[3] != row[3]:
            gap += 0.35
        return gap

    goal_table = ezr.Tbl([list(goals), *(row for _, row in training)])
    inspected = []
    measured = []
    # ezr clips each normalized goal to the same interval.
    lower = 1 / (1 + exp(5.1))
    bound = lower if sign == 1 else -(1 - lower)

    for _ in range(min(budget, len(pending))):
        if measured and not training:
            goal_table = ezr.Tbl([list(goals), *measured])

        labels = training + list(zip(inspected_features, measured)) if measured else training
        examples = [(x, sign * ezr.ydist(goal_table, row)) for x, row in labels]

        if examples:
            incumbent = min(
                (sign * ezr.ydist(goal_table, row) for row in measured),
                default=None,
            )

            def priority(query):
                neighbors = sorted(
                    (distance(query, row), index, score)
                    for index, (row, score) in enumerate(examples)
                )
                cutoff = neighbors[min(7, len(neighbors)) - 1][0]
                weighted = [
                    (1 / (0.05 + gap), score)
                    for gap, _, score in neighbors
                    if gap <= cutoff
                ]
                total = sum(weight for weight, _ in weighted)
                mean = sum(weight * score for weight, score in weighted) / total
                variance = sum(
                    weight * (score - mean) ** 2 for weight, score in weighted
                ) / total
                spread = sqrt(variance + 0.02 ** 2)
                if incumbent is None:
                    return mean - 0.5 * spread

                improvement = incumbent - mean
                z = improvement / spread
                expected = (
                    improvement * 0.5 * erfc(-z / sqrt(2))
                    + spread * exp(-0.5 * z * z) / sqrt(2 * pi)
                )
                return -expected

            car_id = min(pending, key=lambda car_id: priority(pending[car_id]))
        else:
            car_id = next(iter(pending))
            inspected_features = []

        if not inspected:
            inspected_features = []
        inspected_features.append(pending.pop(car_id))
        result = oracle(car_id)
        inspected.append(car_id)
        measured.append([result[name] for name in goals])

        if training and sign * ezr.ydist(goal_table, measured[-1]) <= bound + 1e-12:
            break

    if not training:
        goal_table = ezr.Tbl([list(goals), *measured])
    best_index = min(
        range(len(measured)),
        key=lambda index: sign * ezr.ydist(goal_table, measured[index]),
    )
    return {"selected_id": inspected[best_index], "inspected_ids": inspected}
