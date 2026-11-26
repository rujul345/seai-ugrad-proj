import random
from itertools import product
from math import fsum

from sklearn.ensemble import GradientBoostingClassifier


def fix(train, car, target, allowed_changes):
    """Find a minimum-cost edit and the closest qualifying car in stock."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    rows = [tuple(vehicle[column] for column in columns) for vehicle in train]
    domains = [sorted(set(values)) for values in zip(*rows)]
    spans = [values[-1] - values[0] for values in domains]

    def meets_target(vehicle):
        return all(
            vehicle[goal] <= threshold if goal.endswith("-")
            else vehicle[goal] >= threshold
            for goal, threshold in target.items()
        )

    qualifying = [meets_target(vehicle) for vehicle in train]
    if not any(qualifying):
        return result

    def distance(row, weights):
        return fsum(
            weight * (abs(value - old) / span)
            for value, old, span, weight in zip(row, original, spans, weights)
            if span and value != old
        )

    similarity_weights = [allowed_changes.get(column, 1.0) for column in columns]
    result["alternative_id"] = min(
        (distance(row, similarity_weights), vehicle["car_id"])
        for row, vehicle, qualifies in zip(rows, train, qualifying)
        if qualifies
    )[1]

    if not any(column in allowed_changes for column in columns):
        return result

    edit_weights = [allowed_changes.get(column, 0.0) for column in columns]
    options = [
        sorted(set(values) | {old}) if column in allowed_changes else [old]
        for column, values, old in zip(columns, domains, original)
    ]

    def encode(row):
        cylinders, volume, year, origin = row
        return [cylinders, volume, year, *(int(origin == value) for value in (1, 2, 3))]

    # Keep direct evidence for configurations with consistent measured outcomes.
    measured = {}
    for row, qualifies in zip(rows, qualifying):
        measured.setdefault(row, set()).add(qualifies)

    model = None
    if not all(qualifying):
        model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=min(5, max(1, len(train) // 10)),
            random_state=random.getrandbits(32),
        )
        model.fit([encode(row) for row in rows], qualifying)

    best = None
    uncertain = []
    for row in product(*options):
        if row == original:
            continue
        changed_count = sum(value != old for value, old in zip(row, original))
        candidate = (distance(row, edit_weights), changed_count, row)
        if best is not None and candidate >= best:
            continue

        outcomes = measured.get(row)
        if outcomes == {False}:
            continue
        if outcomes == {True} or model is None:
            best = candidate
        else:
            uncertain.append(candidate)

    if uncertain:
        # Check predictions in cost order and stop at the first qualifying edit.
        uncertain = sorted(
            candidate for candidate in uncertain if best is None or candidate < best
        )
        batch_size = 1024
        for start in range(0, len(uncertain), batch_size):
            batch = uncertain[start:start + batch_size]
            probabilities = model.predict_proba(
                [encode(row) for _, _, row in batch]
            )[:, 1]
            predicted_match = next(
                (candidate for candidate, probability in zip(batch, probabilities)
                 if probability >= 0.5),
                None,
            )
            if predicted_match is not None:
                best = predicted_match
                break

    if best is not None:
        result["changes"] = {
            column: value
            for column, value, old in zip(columns, best[2], original)
            if value != old
        }
    return result
