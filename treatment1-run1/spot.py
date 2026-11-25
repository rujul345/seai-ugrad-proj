from math import isfinite
from statistics import median


def spot(train, test):
    """Score and flag unusual measurements and fuel-economy claims."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    valid_cylinders = {3, 4, 5, 6, 8}
    valid_origins = {1, 2, 3}
    floors = {"Volume": 15.0, "Lbs-": 150.0, "Acc+": 1.5, "Mpg+": 4.0}

    def quantile(ordered, fraction):
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])

    def valid_measurement(column, value):
        if value is None or not isfinite(value):
            return False
        if column == "Clndrs":
            return value in valid_cylinders
        if column == "Model":
            return 70 <= value <= 82 and value == int(value)
        return value > 0

    bounds = {}
    scales = {}
    for column in columns:
        values = sorted(car[column] for car in train)
        if values:
            bounds[column] = (values[0], values[-1])
            scales[column] = max(
                quantile(values, 0.9) - quantile(values, 0.1),
                floors.get(column, 1.0),
            )

    # Predict each measurement from the other measurements. MPG never serves
    # as a predictor, so a suspicious claim cannot distort the other checks.
    predictors = {
        "Volume": ("Clndrs", "Lbs-", "Model", "Acc+"),
        "Lbs-": ("Volume", "Clndrs", "Model", "Acc+"),
        "Acc+": ("Volume", "Lbs-", "Clndrs", "Model"),
        "Mpg+": ("Lbs-", "Volume", "Model", "Clndrs", "Acc+"),
    }
    weights = {
        "Clndrs": 1.5,
        "Volume": 2.0,
        "Model": 0.8,
        "Lbs-": 2.0,
        "Acc+": 0.45,
    }

    def residual(car, column):
        observed = car[column]
        if not valid_measurement(column, observed):
            return 0.0

        usable = [
            name for name in predictors[column]
            if valid_measurement(name, car[name])
        ]
        if not usable:
            return 0.0

        def distance(reference):
            total = 0.0
            for name in usable:
                if name == "Clndrs":
                    gap = 0.4 if car[name] != reference[name] else 0.0
                else:
                    gap = (car[name] - reference[name]) / scales[name]
                total += weights[name] * gap * gap
            if car["origin"] in valid_origins and car["origin"] != reference["origin"]:
                total += 0.04
            return total

        neighbors = sorted(
            (distance(reference), reference[column])
            for reference in train
            if reference["car_id"] != car["car_id"]
        )[:12]
        if not neighbors:
            return 0.0

        # A weighted median limits the effect of a single atypical neighbor.
        weighted = sorted(
            (value, 1.0 / (0.025 + gap)) for gap, value in neighbors
        )
        midpoint = sum(weight for _, weight in weighted) / 2.0
        cumulative = 0.0
        for estimate, weight in weighted:
            cumulative += weight
            if cumulative >= midpoint:
                return abs(observed - estimate)
        return abs(observed - weighted[-1][0])

    thresholds = {}
    if len(train) >= 5:
        for column in floors:
            errors = sorted(residual(car, column) for car in train)
            typical = median(errors)
            spread = median(abs(error - typical) for error in errors)
            thresholds[column] = max(
                floors[column],
                quantile(errors, 0.985),
                typical + 4.0 * 1.4826 * spread,
            )

    scores = []
    flags = []
    for car in test:
        score = 0.0 if car["origin"] in valid_origins else 2.0
        for column in columns:
            value = car[column]
            if not valid_measurement(column, value):
                score = max(score, 2.0)
                continue

            if column in floors and column in bounds:
                low, high = bounds[column]
                excess = max(low - value, value - high, 0.0)
                tolerance = max(floors[column], 0.1 * scales[column])
                score = max(score, excess / tolerance)
                if column in thresholds:
                    score = max(score, residual(car, column) / thresholds[column])

        scores.append(float(score))
        flags.append(score > 1.0)

    return {"scores": scores, "flags": flags}
