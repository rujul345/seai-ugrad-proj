from math import isfinite

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from guess import _features, guess


_DISCRETE = ("Clndrs", "Model", "origin")
_MEASUREMENTS = ("Volume", "Lbs-", "Acc+", "Mpg+")
_MIN_ERROR = {"Volume": 10.0, "Lbs-": 150.0, "Acc+": 1.0, "Mpg+": 3.0}


def _measurement_features(car, target):
    inputs = _features(car)
    if target == "Volume":
        del inputs[1]
    inputs.extend(car[name] for name in ("Lbs-", "Acc+") if name != target)
    return inputs


def _predict(train, test, target):
    if target == "Mpg+":
        return guess(train, test)["mpg"]

    model = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=4,
        random_state=0,
    )
    model.fit(
        [_measurement_features(car, target) for car in train],
        [car[target] for car in train],
    )
    return model.predict([_measurement_features(car, target) for car in test])


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    scores = [0.0] * len(test)
    discrete_values = {name: {car[name] for car in train} for name in _DISCRETE}
    bounds = {
        name: (min(car[name] for car in train), max(car[name] for car in train))
        for name in _MEASUREMENTS
        if train
    }

    usable = []
    for index, car in enumerate(test):
        if any(
            car.get(name) is None or not isfinite(car[name])
            for name in (*_DISCRETE, *_MEASUREMENTS)
        ):
            scores[index] = 3.0
            continue

        if (
            car["Clndrs"] <= 0
            or car["Clndrs"] % 1
            or car["Model"] % 1
            or car["origin"] not in (1, 2, 3)
            or any(car[name] <= 0 for name in _MEASUREMENTS)
        ):
            scores[index] = 3.0
            continue

        if train and any(car[name] not in discrete_values[name] for name in _DISCRETE):
            scores[index] = 1.5

        for name, (low, high) in bounds.items():
            value = car[name]
            excess = max(low - value, value - high, 0.0)
            tolerance = max(_MIN_ERROR[name], 0.05 * (high - low))
            scores[index] = max(scores[index], excess / tolerance)

        if scores[index] < 3.0:
            usable.append(index)

    if len(train) >= 10 and usable:
        candidates = [test[index] for index in usable]
        # Interleave rows ordered by model year to represent each era in the folds.
        ordered = sorted(train, key=lambda car: (car["Model"], car["car_id"]))
        folds = [ordered[offset::5] for offset in range(5)]
        for name in _MEASUREMENTS:
            errors = []
            for offset, held_out in enumerate(folds):
                reference = [
                    car
                    for fold_index, fold in enumerate(folds)
                    if fold_index != offset
                    for car in fold
                ]
                errors.extend(
                    abs(car[name] - estimate)
                    for car, estimate in zip(held_out, _predict(reference, held_out, name))
                )

            cutoff = max(_MIN_ERROR[name], float(np.quantile(errors, 0.98)))
            for index, estimate in zip(usable, _predict(train, candidates, name)):
                error = abs(test[index][name] - estimate)
                scores[index] = max(scores[index], float(error / cutoff))

    return {"scores": [float(score) for score in scores],
            "flags": [bool(score > 1.0) for score in scores]}
