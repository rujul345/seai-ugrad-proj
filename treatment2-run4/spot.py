from math import isfinite

from guess import guess


_INPUTS = ("Clndrs", "Volume", "Model", "origin")
_TARGETS = ("Lbs-", "Acc+", "Mpg+")
_DISCRETE = {
    "Clndrs": (3, 4, 5, 6, 8),
    "origin": (1, 2, 3),
}


def _quantile(values, fraction):
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def _outside(value, low, high):
    return max(low - value, value - high, 0.0)


def _predict(peers, car, target):
    # The MPG estimator can use any measured target as its response.
    examples = peers if target == "Mpg+" else [
        dict(peer, **{"Mpg+": peer[target]}) for peer in peers
    ]
    return guess(examples, [car])["mpg"][0]


def spot(train, test):
    """Return suspicion scores and flags in test order."""
    if not test:
        return {"scores": [], "flags": []}

    ranges = {}
    cylinder_volumes = {}
    residual_limits = {}
    if train:
        for name, minimum_margin in (
            ("Volume", 12.0),
            ("Model", 1.0),
            ("Lbs-", 150.0),
            ("Acc+", 1.0),
            ("Mpg+", 3.0),
        ):
            values = [car[name] for car in train]
            low, high = min(values), max(values)
            ranges[name] = (low, high, max(minimum_margin, 0.05 * (high - low)))

        for car in train:
            cylinder_volumes.setdefault(car["Clndrs"], []).append(car["Volume"])

        for target, minimum_limit in (
            ("Lbs-", 400.0),
            ("Acc+", 3.5),
            ("Mpg+", 7.0),
        ):
            errors = []
            for index, car in enumerate(train):
                peers = train[:index] + train[index + 1:]
                if peers:
                    errors.append(car[target] - _predict(peers, car, target))
            if errors:
                # Calibrate both tails on cars held out of their own predictions.
                residual_limits[target] = (
                    max(minimum_limit, -_quantile(errors, 0.02)),
                    max(minimum_limit, _quantile(errors, 0.98)),
                )

    scores = []
    for car in test:
        if any(
            car[name] is None or not isfinite(car[name])
            for name in _INPUTS + _TARGETS
        ):
            scores.append(10.0)
            continue

        score = max(
            (1.5 for name, allowed in _DISCRETE.items() if car[name] not in allowed),
            default=0.0,
        )
        for name, (low, high, margin) in ranges.items():
            score = max(score, _outside(car[name], low, high) / margin)

        volumes = cylinder_volumes.get(car["Clndrs"], ())
        if len(volumes) >= 5:
            low, high = min(volumes), max(volumes)
            margin = max(12.0, 0.15 * (high - low))
            score = max(score, _outside(car["Volume"], low, high) / margin)

        peers = [example for example in train if example["car_id"] != car["car_id"]]
        if peers:
            for target, (lower_limit, upper_limit) in residual_limits.items():
                error = car[target] - _predict(peers, car, target)
                score = max(score, -error / lower_limit, error / upper_limit)

        scores.append(float(score))

    return {"scores": scores, "flags": [score > 1.0 for score in scores]}
