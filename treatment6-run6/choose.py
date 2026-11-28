import ezr
from guess import guess


_FEATURES = ("Clndrs", "Volume", "Model", "origin")
_GOALS = ("Lbs-", "Acc+", "Mpg+")
_FEATURE_WEIGHTS = (0.5, 2.0, 1.0, 0.1)


def _features(car):
    return ["?" if car[name] is None else car[name] for name in _FEATURES]


def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select the best or worst inspected candidate."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    direction = 1 if objective == "best" else -1
    remaining = list(candidates)
    known = list(train)
    inspected = []

    goal_rows = [[car[name] for name in _GOALS] for car in known]
    goal_table = ezr.Tbl([list(_GOALS), *goal_rows]) if known else None
    feature_table = ezr.Tbl([list(_FEATURES), *map(_features, remaining)])
    for car in known:
        ezr.addRow(feature_table, _features(car))

    while remaining and len(inspected) < budget:
        index = 0
        if known:
            mpg_predictions = guess(known, remaining)["mpg"]
            reference = [
                (_features(car), sum(
                    (ezr.norm(column, car[column.txt]) - column.goal) ** 2
                    for column in goal_table.y[:2]
                ))
                for car in known
            ]

            def priority(i):
                query = _features(remaining[i])
                neighbors = sorted(
                    (
                        sum(
                            weight * ezr.gap(column, query[column.at], row[column.at]) ** 2
                            for column, weight in zip(feature_table.x, _FEATURE_WEIGHTS)
                        ),
                        loss,
                    )
                    for row, loss in reference
                )
                exact_losses = [loss for distance, loss in neighbors if distance == 0]
                if exact_losses:
                    other_loss = sum(exact_losses) / len(exact_losses)
                else:
                    weighted_losses = total_weight = 0.0
                    for distance, loss in neighbors[:7]:
                        weight = 1.0 / (distance + 0.0025)
                        weighted_losses += weight * loss
                        total_weight += weight
                    other_loss = weighted_losses / total_weight

                mpg_column = goal_table.y[2]
                mpg_loss = (ezr.norm(mpg_column, mpg_predictions[i]) - mpg_column.goal) ** 2
                return direction * (other_loss + mpg_loss)

            index = min(range(len(remaining)), key=priority)

        car = remaining.pop(index)
        measured_goals = oracle(car["car_id"])
        measured = {**car, **measured_goals}
        inspected.append(measured)
        known.append(measured)
        if not train:
            goal_table = ezr.Tbl([
                list(_GOALS),
                *([row[name] for name in _GOALS] for row in inspected),
            ])

    selected = min(
        inspected,
        key=lambda car: direction * ezr.ydist(
            goal_table, [car[name] for name in _GOALS]
        ),
    )
    return {
        "selected_id": selected["car_id"],
        "inspected_ids": [car["car_id"] for car in inspected],
    }
