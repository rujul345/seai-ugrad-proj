from itertools import product
from random import randrange

from sklearn.ensemble import GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find the lowest-cost supported edit and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in names)
    profiles = [tuple(row[name] for name in names) for row in train]
    observed_values = [sorted(set(values)) for values in zip(*profiles)]
    spans = [values[-1] - values[0] for values in observed_values]

    def distance(profile, weights):
        return sum(
            weight * abs(new - old) / span
            for new, old, span, weight in zip(profile, original, spans, weights)
            if span
        )

    def reaches(goal, value):
        threshold = target[goal]
        return value <= threshold if goal.endswith("-") else value >= threshold

    # A measured qualifying profile can support an edit directly.
    measured = {}
    alternative = None
    similarity_weights = [allowed_changes.get(name, 1.0) for name in names]
    for row, profile in zip(train, profiles):
        qualifies = all(reaches(goal, row[goal]) for goal in target)
        measured[profile] = measured.get(profile, False) or qualifies
        if qualifies:
            rank = (distance(profile, similarity_weights), row["car_id"])
            if alternative is None or rank < alternative:
                alternative = rank

    if alternative is not None:
        result["alternative_id"] = alternative[1]

    if not any(name in allowed_changes for name in names):
        return result

    # Keep discrete inputs valid by searching values observed for each column.
    choices = [
        sorted(set(values) | {old}) if name in allowed_changes else [old]
        for name, old, values in zip(names, original, observed_values)
    ]
    edit_weights = [allowed_changes.get(name, 0.0) for name in names]

    def edit_rank(profile):
        return (
            distance(profile, edit_weights),
            sum(new != old for new, old in zip(profile, original)),
            profile,
        )

    best_measured = None
    unmeasured = []
    for profile in product(*choices):
        if profile == original:
            continue
        if profile in measured:
            if measured[profile]:
                rank = edit_rank(profile)
                if best_measured is None or rank < best_measured:
                    best_measured = rank
        else:
            unmeasured.append(edit_rank(profile))

    if best_measured is not None:
        unmeasured = [rank for rank in unmeasured if rank < best_measured]

    def encode(profile):
        cylinders, volume, year, origin = profile
        return [cylinders, volume, year, origin == 1, origin == 2, origin == 3]

    if unmeasured:
        training_features = [encode(profile) for profile in profiles]
        for goal in target:
            values = [row[goal] for row in train]
            low, high = min(values), max(values)
            favorable = low if goal.endswith("-") else high
            unfavorable = high if goal.endswith("-") else low
            if not reaches(goal, favorable):
                unmeasured = []
                break
            if reaches(goal, unfavorable):
                continue

            model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=min(5, max(1, len(train) // 10)),
                random_state=randrange(2**32),
            )
            model.fit(training_features, values)
            predictions = model.predict([encode(rank[2]) for rank in unmeasured])
            unmeasured = [
                rank
                for rank, prediction in zip(unmeasured, predictions)
                if reaches(goal, prediction)
            ]
            if not unmeasured:
                break

    best = min(unmeasured, default=best_measured)
    if best is not None:
        result["changes"] = {
            name: new
            for name, old, new in zip(names, original, best[2])
            if new != old
        }
    return result
