import random
from itertools import product

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor


def fix(train, car, target, allowed_changes):
    """Find low-cost input changes and the closest measured alternative."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in names)
    profiles = [tuple(row[name] for name in names) for row in train]
    domains = [sorted(set(values)) for values in zip(*profiles)]
    spans = [values[-1] - values[0] for values in domains]

    def meets_target(row):
        return all(
            row[goal] <= threshold if goal.endswith("-") else row[goal] >= threshold
            for goal, threshold in target.items()
        )

    def distance(profile):
        # An origin mismatch counts as one categorical difference.
        return sum(
            abs(new - old) / span
            for new, old, span in zip(profile[:3], original[:3], spans[:3])
            if span
        ) + (profile[3] != original[3])

    qualifying = [
        (distance(profile), int(row["car_id"]))
        for row, profile in zip(train, profiles)
        if meets_target(row)
    ]
    if qualifying:
        result["alternative_id"] = min(qualifying)[1]

    if meets_target(car) or not any(name in allowed_changes for name in names):
        return result

    # Search observed values for each editable input, including combinations
    # that do not occur together in a single training car.
    options = []
    for name, old, values, span in zip(names, original, domains, spans):
        choices = [(old, 0.0)]
        if name in allowed_changes:
            weight = allowed_changes[name]
            # For a constant column, its sole observed value is the only
            # possible replacement. Use a unit span if the car differs.
            choices.extend(
                (value, weight * abs(value - old) / (span or 1))
                for value in values
                if value != old
            )
        options.append(choices)

    candidates = []
    for combination in product(*options):
        profile = tuple(value for value, _ in combination)
        changed_count = sum(new != old for new, old in zip(profile, original))
        if changed_count:
            cost = sum(cost for _, cost in combination)
            candidates.append((cost, changed_count, profile))
    candidates.sort()

    # Average measured goals when multiple cars share the same inputs.
    goals = tuple(target)
    directions = np.array([-1 if goal.endswith("-") else 1 for goal in goals])
    thresholds = np.array([target[goal] for goal in goals]) * directions
    measured = np.array([[row[goal] for goal in goals] for row in train])
    measured = measured * directions
    if np.any(measured.max(axis=0) < thresholds):
        return result

    observations = {}
    for profile, values in zip(profiles, measured):
        observations.setdefault(profile, []).append(values)
    observed_passes = {
        profile: bool(np.all(np.mean(values, axis=0) >= thresholds))
        for profile, values in observations.items()
    }

    def encode(profile):
        cylinders, volume, year, origin = profile
        return [cylinders, volume, year, origin == 1, origin == 2, origin == 3]

    model = None
    for start in range(0, len(candidates), 512):
        batch = [profile for _, _, profile in candidates[start:start + 512]]
        unobserved = [profile for profile in batch if profile not in observed_passes]
        predicted_passes = {}
        if unobserved:
            if model is None:
                model = ExtraTreesRegressor(
                    n_estimators=192,
                    min_samples_leaf=min(3, max(1, len(train) // 4)),
                    random_state=random.randrange(2**32),
                )
                model.fit(
                    [encode(profile) for profile in profiles],
                    measured[:, 0] if len(goals) == 1 else measured,
                )
            predictions = model.predict([encode(profile) for profile in unobserved])
            passes = np.all(predictions.reshape(-1, len(goals)) >= thresholds, axis=1)
            predicted_passes = dict(zip(unobserved, passes))

        for profile in batch:
            if observed_passes.get(profile, predicted_passes.get(profile, False)):
                result["changes"] = {
                    name: new
                    for name, old, new in zip(names, original, profile)
                    if new != old
                }
                return result

    return result
