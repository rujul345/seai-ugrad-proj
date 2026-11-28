from math import isfinite
from statistics import median

import ezr
from choose import _FEATURES, _FEATURE_WEIGHTS
from guess import guess


_MEASUREMENTS = (*_FEATURES, "Lbs-", "Acc+", "Mpg+")
_NUMERIC = tuple(name for name in _MEASUREMENTS if name != "origin")
_CONTEXT = {
    "Volume": ("Clndrs", "Lbs-", "Model", "origin"),
    "Lbs-": _FEATURES,
    "Acc+": (*_FEATURES, "Lbs-"),
    "Mpg+": (*_FEATURES, "Lbs-"),
}
_SCALE_FLOORS = {"Volume": 18.0, "Lbs-": 225.0, "Acc+": 1.5, "Mpg+": 3.0}
_WEIGHTS = dict(zip(_FEATURES, _FEATURE_WEIGHTS), **{"Lbs-": 2.0})


def _profile(reference):
    table = ezr.Tbl([
        list(_MEASUREMENTS),
        *([car[name] for name in _MEASUREMENTS] for car in reference),
    ])
    columns = {column.txt: column for column in table.cols.values()}
    bounds = {
        name: (
            min(car[name] for car in reference),
            max(car[name] for car in reference),
        )
        for name in _NUMERIC
    }
    return columns, bounds


def _peer_score(car, reference, columns, name, fields):
    ranked = sorted(
        reference,
        key=lambda peer: sum(
            _WEIGHTS[field] * ezr.gap(columns[field], car[field], peer[field]) ** 2
            for field in fields
        ),
    )
    values = [peer[name] for peer in ranked[:11]]
    center = median(values)
    spread = max(
        _SCALE_FLOORS[name],
        1.4826 * median(abs(value - center) for value in values),
    )
    return abs(car[name] - center) / spread


def spot(train, test):
    """Score unusual measurements and suspicious MPG claims in test order."""
    scores = []
    flags = []
    if not test:
        return {"scores": scores, "flags": flags}

    feature_valid = [
        car["origin"] in (1, 2, 3)
        and all(car[name] is not None and isfinite(car[name]) for name in _FEATURES[:-1])
        for car in test
    ]
    independent = [car for car, valid in zip(test, feature_valid) if valid]
    predictions = iter(guess(train, independent)["mpg"] if train else [])
    train_ids = {car["car_id"] for car in train}
    full_profile = _profile(train) if train else None

    for car, valid in zip(test, feature_valid):
        predicted = next(predictions) if train and valid else None
        reference = train
        profile = full_profile
        if car["car_id"] in train_ids:
            reference = [peer for peer in train if peer["car_id"] != car["car_id"]]
            profile = _profile(reference) if reference else None
            predicted = guess(reference, [car])["mpg"][0] if reference and valid else None

        usable = {
            name for name in _NUMERIC
            if car[name] is not None and isfinite(car[name]) and car[name] > 0
        }
        if car["origin"] in (1, 2, 3):
            usable.add("origin")

        score = 0.0 if len(usable) == len(_MEASUREMENTS) else 5.0
        if any(
            car[name] != int(car[name])
            for name in ("Clndrs", "Model") if name in usable
        ):
            score = max(score, 5.0)

        if profile is not None:
            columns, bounds = profile
            for name in _NUMERIC:
                if name in usable:
                    low, high = bounds[name]
                    excess = max(low - car[name], car[name] - high, 0.0)
                    scale = max((high - low) / 12, abs(low) * 0.02, 1.0)
                    score = max(score, excess / scale)

            if len(reference) >= 5:
                for name, fields in _CONTEXT.items():
                    if name in usable and all(field in usable for field in fields):
                        score = max(score, _peer_score(
                            car, reference, columns, name, fields,
                        ))

            if predicted is not None and "Mpg+" in usable:
                score = max(score, abs(car["Mpg+"] - predicted) / 3.0)

        scores.append(float(score))
        flags.append(score >= 3.25)

    return {"scores": scores, "flags": flags}
