import math
import random
from itertools import islice, product

from sklearn.ensemble import GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature change and the closest qualifying car."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    names = ("Clndrs", "Volume", "Model", "origin")
    observed = [tuple(row[name] for name in names) for row in train]
    original = tuple(car[name] for name in names)
    domains = [sorted(set(values)) for values in zip(*observed)]
    spans = [values[-1] - values[0] for values in domains]
    goals = [
        (name, threshold, name.endswith("+"))
        for name, threshold in target.items()
    ]

    def meets_target(row):
        return all(
            row[name] >= threshold if maximize else row[name] <= threshold
            for name, threshold, maximize in goals
        )

    def distance(values):
        return math.fsum(
            abs(new - old) / span
            for new, old, span in zip(values, original, spans)
            if span
        )

    qualifying = [
        (distance(values), row["car_id"], values)
        for row, values in zip(train, observed)
        if meets_target(row)
    ]
    alternative_id = min(qualifying)[1] if qualifying else None
    result = {"changes": {}, "alternative_id": alternative_id}

    if meets_target(car):
        return result

    def encode(values):
        cylinders, volume, year, origin = values
        return [cylinders, volume, year, origin == 1, origin == 2, origin == 3]

    options = []
    for name, old, values, span in zip(names, original, domains, spans):
        choices = [(old, 0.0)]
        if name in allowed_changes and span:
            weight = allowed_changes[name]
            choices.extend(
                (value, weight * abs(value - old) / span)
                for value in values
                if value != old
            )
        options.append(choices)

    # Search combinations of observed values, including single-feature edits.
    candidates = []
    for combination in product(*options):
        values = tuple(value for value, _ in combination)
        changed_count = sum(new != old for new, old in zip(values, original))
        if changed_count:
            cost = math.fsum(cost for _, cost in combination)
            candidates.append((cost, changed_count, values))
    candidates.sort()

    measured = set(observed)
    passing = {values for _, _, values in qualifying}
    models = None
    ordered = iter(candidates)
    while batch := list(islice(ordered, 512)):
        unmeasured = [values for _, _, values in batch if values not in measured]
        predicted_passing = set()
        if unmeasured:
            if models is None:
                training_features = [encode(values) for values in observed]
                models = []
                for name, threshold, maximize in goals:
                    model = GradientBoostingRegressor(
                        n_estimators=200,
                        learning_rate=0.04,
                        max_depth=2,
                        min_samples_leaf=5,
                        random_state=random.getrandbits(32),
                    )
                    model.fit(training_features, [row[name] for row in train])
                    models.append((model, threshold, maximize))

            features = [encode(values) for values in unmeasured]
            checks = []
            for model, threshold, maximize in models:
                predictions = model.predict(features)
                checks.append(
                    predictions >= threshold if maximize else predictions <= threshold
                )
            predicted_passing.update(
                values for values, passes in zip(unmeasured, zip(*checks))
                if all(passes)
            )

        for _, _, values in batch:
            # Use measured outcomes where available and predictions elsewhere.
            if values in passing or values in predicted_passing:
                result["changes"] = {
                    name: new
                    for name, old, new in zip(names, original, values)
                    if new != old
                }
                return result

    return result
