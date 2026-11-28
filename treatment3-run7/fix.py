import random
from itertools import product
from math import fsum

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying yard car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    names = ("Clndrs", "Volume", "Model", "origin")
    observed_values = [sorted({row[name] for row in train}) for name in names]
    spans = [values[-1] - values[0] for values in observed_values]
    original = tuple(car[name] for name in names)
    goals = tuple(target)
    thresholds = np.asarray([target[goal] for goal in goals], dtype=float)
    directions = np.asarray(
        [-1 if goal.endswith("-") else 1 for goal in goals]
    )

    def meets_target(values):
        return np.all((values - thresholds) * directions >= 0, axis=1)

    def encode(profiles):
        values = np.asarray(profiles, dtype=float)
        return np.column_stack(
            (values[:, :3], values[:, 3, None] == np.array([1, 2, 3]))
        )

    profiles = [tuple(row[name] for name in names) for row in train]
    measured = np.asarray(
        [[row[goal] for goal in goals] for row in train], dtype=float
    )
    qualifying = meets_target(measured)

    def alternative_key(index):
        profile = profiles[index]
        distance = fsum(
            abs(new - old) / span if span and name != "origin" else new != old
            for name, span, new, old in zip(names, spans, profile, original)
        )
        return distance, train[index]["car_id"]

    if qualifying.any():
        closest = min(np.flatnonzero(qualifying), key=alternative_key)
        result["alternative_id"] = int(train[closest]["car_id"])

    if not goals or not allowed_changes:
        return result

    # Search observed values for each mutable input, including combinations
    # that were never stocked. Keep the original value available in each slot.
    options = []
    for name, old, values, span in zip(names, original, observed_values, spans):
        choices = [(old, 0.0)]
        if name in allowed_changes:
            # A constant column provides no scale for a nonzero difference.
            scale = span or abs(values[0] - old) or 1
            weight = allowed_changes[name]
            choices.extend(
                (new, weight * abs(new - old) / scale)
                for new in values
                if new != old
            )
        options.append(choices)

    # For stocked profiles, use measured outcomes. Multiple cars can share
    # the same inputs, so retain whether any one met all goals together.
    stocked = dict.fromkeys(profiles, False)
    for profile, qualifies in zip(profiles, qualifying):
        if qualifies:
            stocked[profile] = True

    best_profile = None
    best_key = None
    unseen = []
    for combination in product(*options):
        profile = tuple(value for value, _ in combination)
        if profile == original:
            continue
        cost = fsum(cost for _, cost in combination)
        changes = sum(new != old for new, old in zip(profile, original))
        key = (cost, changes, profile)
        if profile not in stocked:
            unseen.append(key)
        elif stocked[profile] and (best_key is None or key < best_key):
            best_key = key
            best_profile = profile

    unseen = sorted(key for key in unseen if best_key is None or key < best_key)
    if unseen:
        training_features = encode(profiles)
        candidate_features = encode([key[2] for key in unseen])
        trees = ExtraTreesRegressor(
            n_estimators=120,
            min_samples_leaf=3,
            random_state=random.getrandbits(32),
        )
        tree_targets = measured[:, 0] if len(goals) == 1 else measured
        trees.fit(training_features, tree_targets)
        predictions = trees.predict(candidate_features).reshape(-1, len(goals))

        if len(train) >= 12:
            for index in range(len(goals)):
                boosting = GradientBoostingRegressor(
                    n_estimators=160,
                    learning_rate=0.04,
                    max_depth=2,
                    min_samples_leaf=5,
                    random_state=random.getrandbits(32),
                )
                boosting.fit(training_features, measured[:, index])
                predictions[:, index] = (
                    0.7 * boosting.predict(candidate_features)
                    + 0.3 * predictions[:, index]
                )

        feasible = np.flatnonzero(meets_target(predictions))
        if feasible.size:
            best_profile = unseen[feasible[0]][2]

    if best_profile is not None:
        result["changes"] = {
            name: new
            for name, old, new in zip(names, original, best_profile)
            if new != old
        }
    return result
