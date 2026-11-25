from math import log1p

from guess import guess


def _features(car):
    engine_size = (log1p(car["Volume"]) - log1p(150.0)) / 0.6
    year = (car["Model"] - 76.0) / 4.0
    cylinders = (car["Clndrs"] - 5.0) / 2.0
    european = float(car["origin"] == 2)
    japanese = float(car["origin"] == 3)
    return (
        engine_size,
        engine_size ** 2,
        year,
        year ** 2,
        cylinders,
        european,
        japanese,
        engine_size * year,
        engine_size * european,
        engine_size * japanese,
    )


def _fit_trend(train):
    """Fit a ridge regression with an unpenalized intercept."""
    rows = [_features(car) for car in train]
    size = len(rows)
    target_mean = sum(car["Mpg+"] for car in train) / size
    feature_means = [sum(column) / size for column in zip(*rows)]
    columns = [
        [value - mean for value in column]
        for column, mean in zip(zip(*rows), feature_means)
    ]
    residuals = [car["Mpg+"] - target_mean for car in train]
    coefficients = [0.0] * len(columns)
    penalty = max(1.0, 0.01 * size)
    denominators = [
        sum(value * value for value in column) + penalty for column in columns
    ]

    for _ in range(200):
        largest_change = 0.0
        for index, column in enumerate(columns):
            gradient = sum(
                value * error for value, error in zip(column, residuals)
            ) - penalty * coefficients[index]
            change = gradient / denominators[index]
            coefficients[index] += change
            largest_change = max(largest_change, abs(change))
            for row_index, value in enumerate(column):
                residuals[row_index] -= change * value
        if largest_change < 1e-7:
            break

    return target_mean, feature_means, coefficients


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    predictions = guess(train, test)["mpg"]
    if len(train) >= 20 and test:
        target_mean, feature_means, coefficients = _fit_trend(train)
        for index, car in enumerate(test):
            if any(car.get(name) is None for name in (
                "Volume", "Model", "Clndrs", "origin"
            )):
                continue
            trend = target_mean + sum(
                coefficient * (value - mean)
                for coefficient, value, mean in zip(
                    coefficients, _features(car), feature_means
                )
            )
            predictions[index] = 0.65 * trend + 0.35 * predictions[index]

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
