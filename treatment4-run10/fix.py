from itertools import product
from math import fsum

from sklearn.ensemble import GradientBoostingRegressor

from guess import _features, guess


_INPUTS = ("Clndrs", "Volume", "Model", "origin")


def fix(train, car, target, allowed_changes):
    """Find a minimum-cost predicted change and a measured alternative."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    def meets_goal(goal, value):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    observed = {name: sorted({row[name] for row in train}) for name in _INPUTS}
    spans = {name: values[-1] - values[0] for name, values in observed.items()}

    def difference(name, value):
        gap = abs(value - car[name])
        return gap / spans[name] if spans[name] else float(gap != 0)

    qualifying = [
        row for row in train if all(meets_goal(goal, row[goal]) for goal in target)
    ]

    def alternative_rank(row):
        distance = fsum(
            allowed_changes.get(name, 1.0) * difference(name, row[name])
            for name in _INPUTS
        )
        return distance, row["car_id"]

    alternative = min(qualifying, key=alternative_rank, default=None)
    result = {
        "changes": {},
        "alternative_id": alternative["car_id"] if alternative is not None else None,
    }

    mutable = [name for name in _INPUTS if name in allowed_changes]
    if not mutable:
        return result

    # Retain the original value as an option even if it was absent from train.
    options = [sorted({car[name], *observed[name]}) for name in mutable]
    costs = {
        name: {
            value: allowed_changes[name] * difference(name, value)
            for value in values
        }
        for name, values in zip(mutable, options)
    }
    base = {name: car[name] for name in _INPUTS}
    candidates = []
    ranks = []
    for values in product(*options):
        changes = {
            name: value
            for name, value in zip(mutable, values)
            if value != car[name]
        }
        if changes:
            candidates.append({**base, **changes})
            ranks.append(
                (fsum(costs[name][value] for name, value in changes.items()), len(changes))
            )

    if not candidates:
        return result

    # A measured car with the full proposed input profile also supports a change.
    measured_profiles = {tuple(row[name] for name in _INPUTS) for row in qualifying}
    predicted_to_qualify = [True] * len(candidates)
    train_features = [_features(row) for row in train]
    candidate_features = [_features(row) for row in candidates]

    for goal in target:
        outcomes = [row[goal] for row in train]
        if min(outcomes) == max(outcomes):
            estimates = [outcomes[0]] * len(candidates)
        elif goal == "Mpg+":
            estimates = guess(train, candidates)["mpg"]
        else:
            model = GradientBoostingRegressor(
                n_estimators=180,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=3,
                random_state=0,
            )
            model.fit(train_features, outcomes)
            estimates = model.predict(candidate_features)

        predicted_to_qualify = [
            qualifies and meets_goal(goal, estimate)
            for qualifies, estimate in zip(predicted_to_qualify, estimates)
        ]

    best = min(
        (
            index
            for index, candidate in enumerate(candidates)
            if predicted_to_qualify[index]
            or tuple(candidate[name] for name in _INPUTS) in measured_profiles
        ),
        key=ranks.__getitem__,
        default=None,
    )
    if best is not None:
        result["changes"] = {
            name: candidates[best][name]
            for name in mutable
            if candidates[best][name] != car[name]
        }
    return result
