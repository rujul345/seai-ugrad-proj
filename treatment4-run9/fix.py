import random
from itertools import product

from sklearn.ensemble import ExtraTreesRegressor

from guess import guess


_INPUTS = ("Clndrs", "Volume", "Model", "origin")


def _meets(goals, target):
    return all(
        goals[name] >= threshold if name.endswith("+") else goals[name] <= threshold
        for name, threshold in target.items()
    )


def _model_features(car):
    return [
        car["Clndrs"],
        car["Volume"],
        car["Model"],
        int(car["origin"] == 1),
        int(car["origin"] == 2),
        int(car["origin"] == 3),
    ]


def fix(train, car, target, allowed_changes):
    if not train:
        return {"changes": {}, "alternative_id": None}

    observed_values = {
        name: sorted({reference[name] for reference in train})
        for name in _INPUTS
    }
    spans = {
        name: values[-1] - values[0]
        for name, values in observed_values.items()
    }

    def column_cost(name, value):
        if not spans[name]:
            return 0.0
        return (
            allowed_changes.get(name, 1.0)
            * abs(value - car[name])
            / spans[name]
        )

    alternative = min(
        (reference for reference in train if _meets(reference, target)),
        key=lambda reference: (
            sum(column_cost(name, reference[name]) for name in _INPUTS),
            reference["car_id"],
        ),
        default=None,
    )
    result = {
        "changes": {},
        "alternative_id": alternative["car_id"] if alternative is not None else None,
    }

    editable = [name for name in _INPUTS if name in allowed_changes]
    if not editable:
        return result

    profiles = {}
    for reference in train:
        profile = tuple(reference[name] for name in _INPUTS)
        profiles.setdefault(profile, []).append(reference)

    # Keep each original value as an option and try observed values for edits.
    options = [
        sorted({car[name], *observed_values[name]})
        if name in allowed_changes else [car[name]]
        for name in _INPUTS
    ]
    candidates = []
    for profile in product(*options):
        inputs = dict(zip(_INPUTS, profile))
        changes = {
            name: inputs[name] for name in editable if inputs[name] != car[name]
        }
        if changes:
            cost = sum(column_cost(name, value) for name, value in changes.items())
            candidates.append((cost, len(changes), profile, inputs, changes))

    candidates.sort(key=lambda candidate: candidate[:3])

    # Use measured goals for exact input matches. Once such a match qualifies,
    # only cheaper candidates or candidates earlier in the tie order matter.
    unmeasured = []
    for _, _, profile, inputs, changes in candidates:
        matches = profiles.get(profile)
        if matches is None:
            unmeasured.append((inputs, changes))
            continue
        goals = {
            name: sum(reference[name] for reference in matches) / len(matches)
            for name in target
        }
        if _meets(goals, target):
            result["changes"] = changes
            break

    if not unmeasured:
        return result

    candidate_inputs = [inputs for inputs, _ in unmeasured]
    predictions = [{} for _ in unmeasured]
    if "Mpg+" in target:
        for goals, mpg in zip(predictions, guess(train, candidate_inputs)["mpg"]):
            goals["Mpg+"] = mpg

    other_goals = [name for name in target if name != "Mpg+"]
    if other_goals:
        model = ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=2,
            random_state=random.randrange(2**32),
        )
        model.fit(
            [_model_features(reference) for reference in train],
            [tuple(reference[name] for name in other_goals) for reference in train]
            if len(other_goals) > 1
            else [reference[other_goals[0]] for reference in train],
        )
        values = model.predict([_model_features(inputs) for inputs in candidate_inputs])
        for goals, row in zip(predictions, values.reshape(-1, len(other_goals))):
            goals.update(zip(other_goals, row))

    for (_, changes), goals in zip(unmeasured, predictions):
        if _meets(goals, target):
            result["changes"] = changes
            break

    return result
