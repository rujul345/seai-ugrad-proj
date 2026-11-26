from math import exp, log1p, sqrt

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    if not test or not train:
        predictions = [0.0] * len(test)
    else:
        # Engine displacement is more informative on a relative scale.
        def numeric_features(car):
            volume = car["Volume"]
            return (
                car["Clndrs"],
                log1p(volume) if volume is not None else None,
                car["Model"],
            )

        training_features = [numeric_features(car) for car in train]
        summaries = [
            ezr.adds(value for value in column if value is not None)
            for column in zip(*training_features)
        ]
        centers = [ezr.mid(column) for column in summaries]
        scales = [ezr.div(column) or 1.0 for column in summaries]

        def encode(values, origin):
            numeric = tuple(
                (value - center) / scale if value is not None else 0.0
                for value, center, scale in zip(values, centers, scales)
            )
            return (*numeric, origin)

        def kernel(left, right):
            cylinders, volume, year, origin = left
            other_cylinders, other_volume, other_year, other_origin = right
            distance = (
                0.20 * (cylinders - other_cylinders) ** 2
                + (volume - other_volume) ** 2
                + 0.65 * (year - other_year) ** 2
            )
            origin_match = origin is not None and origin == other_origin
            # The linear terms carry broad trends beyond the local neighborhoods.
            return (
                1.0
                + 0.35 * volume * other_volume
                + 0.35 * year * other_year
                + (0.75 + 0.25 * origin_match) * exp(-0.5 * distance)
            )

        rows = [
            encode(values, car["origin"])
            for values, car in zip(training_features, train)
        ]
        targets = [float(car["Mpg+"]) for car in train]
        mean = sum(targets) / len(targets)

        # Factor the regularized kernel matrix and solve for centered MPG.
        lower = []
        forward = []
        for i, row in enumerate(rows):
            factors = []
            for j, previous in enumerate(lower):
                residual = kernel(row, rows[j]) - sum(
                    a * b for a, b in zip(factors, previous)
                )
                factors.append(residual / previous[j])
            diagonal = sqrt(kernel(row, row) + 0.20 - sum(x * x for x in factors))
            forward.append(
                (targets[i] - mean - sum(a * b for a, b in zip(factors, forward)))
                / diagonal
            )
            lower.append([*factors, diagonal])

        coefficients = [0.0] * len(rows)
        for i in reversed(range(len(rows))):
            residual = forward[i] - sum(
                lower[j][i] * coefficients[j] for j in range(i + 1, len(rows))
            )
            coefficients[i] = residual / lower[i][i]

        predictions = []
        for car in test:
            query = encode(numeric_features(car), car["origin"])
            predictions.append(
                mean + sum(weight * kernel(query, row)
                           for weight, row in zip(coefficients, rows))
            )

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
