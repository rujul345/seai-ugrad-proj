import random
from itertools import product
from math import fsum

from sklearn.ensemble import GradientBoostingClassifier


def fix(train, car, target, allowed_changes):
    """Suggest a low-cost edit and find the closest qualifying training car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    inputs = ("Clndrs", "Volume", "Model", "origin")
    editable = tuple(name for name in inputs if name in allowed_changes)
    values = {name: sorted({row[name] for row in train}) for name in inputs}
    spans = {name: values[name][-1] - values[name][0] for name in inputs}
    original = tuple(car[name] for name in inputs)

    def meets_target(row):
        return all(
            row[name] <= threshold if name.endswith("-") else row[name] >= threshold
            for name, threshold in target.items()
        )

    def distance(values, weights):
        return fsum(
            weights.get(name, 1.0) * abs(value - old) / spans[name]
            for name, value, old in zip(inputs, values, original)
            if spans[name]
        )

    def encode(values):
        cylinders, volume, model, origin = values
        return [cylinders, volume, model, origin == 1, origin == 2, origin == 3]

    rows = [tuple(row[name] for name in inputs) for row in train]
    labels = [meets_target(row) for row in train]
    alternatives = [
        (distance(values, allowed_changes), int(row["car_id"]))
        for row, values, meets in zip(train, rows, labels)
        if meets
    ]
    if not alternatives:
        return result
    result["alternative_id"] = min(alternatives)[1]
    if not editable:
        return result

    # Use measured outcomes when a candidate's full input profile has been seen.
    evidence = {}
    for profile, meets in zip(rows, labels):
        successes, count = evidence.get(profile, (0, 0))
        evidence[profile] = (successes + meets, count + 1)

    # Search combinations of observed values while keeping other inputs fixed.
    domains = [
        sorted(set(values[name]) | {old}) if name in allowed_changes else (old,)
        for name, old in zip(inputs, original)
    ]
    candidates = []
    for profile in product(*domains):
        if profile == original:
            continue
        successes, count = evidence.get(profile, (0, 0))
        if count and successes * 2 <= count:
            continue
        edits = sum(value != old for value, old in zip(profile, original))
        candidates.append((distance(profile, allowed_changes), edits, profile))

    candidates.sort()
    model = None
    # Predict joint success so the same candidate must satisfy every threshold.
    for start in range(0, len(candidates), 512):
        batch = [profile for _, _, profile in candidates[start:start + 512]]
        unknown = [profile for profile in batch if profile not in evidence]
        predictions = {}
        if unknown and not all(labels):
            if model is None:
                model = GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.05,
                    max_depth=2,
                    min_samples_leaf=min(5, max(1, len(train) // 10)),
                    random_state=random.randrange(2**32),
                )
                model.fit([encode(profile) for profile in rows], labels)
            probabilities = model.predict_proba([encode(profile) for profile in unknown])
            predictions = {
                profile: probability >= 0.5
                for profile, (_, probability) in zip(unknown, probabilities)
            }

        for profile in batch:
            if profile in evidence or predictions.get(profile, False):
                result["changes"] = {
                    name: value
                    for name, value, old in zip(inputs, profile, original)
                    if value != old
                }
                return result

    return result
