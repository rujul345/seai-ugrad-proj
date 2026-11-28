from math import exp, log, sqrt

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = []
    if test and train:
        features = ("Clndrs", "Volume", "Model", "origin")

        def feature_row(car):
            row = [car[name] if car[name] is not None else "?" for name in features]
            if row[1] != "?":
                row[1] = log(row[1])
            return row

        table = ezr.Tbl([list(features), *map(feature_row, train)])
        cylinders, volume, year, origin = table.x
        targets = [float(car["Mpg+"]) for car in train]
        center = sum(targets) / len(targets)
        volume_scale = max(0.3, volume.sd)

        def encode(row):
            return tuple(
                ezr.mid(column) if value == "?" else value
                for column, value in zip(table.x, row)
            )

        def similarity(left, right):
            cylinder_gap = (left[cylinders.at] - right[cylinders.at]) / 2.0
            volume_gap = (left[volume.at] - right[volume.at]) / volume_scale
            year_gap = (left[year.at] - right[year.at]) / 5.0
            origin_gap = left[origin.at] != right[origin.at]
            distance = (
                0.35 * cylinder_gap ** 2
                + volume_gap ** 2
                + year_gap ** 2
                + 0.3 * origin_gap
            )
            return 0.7 * exp(-0.5 * distance) + 0.3 * exp(-0.125 * distance)

        rows = [encode(row) for row in table.rows]

        # Factor the regularized similarity matrix and solve for MPG weights.
        lower = []
        forward = []
        for i, row in enumerate(rows):
            factor_row = []
            for j, previous in enumerate(lower):
                shared = sum(a * b for a, b in zip(factor_row, previous))
                factor_row.append((similarity(row, rows[j]) - shared) / previous[j])
            diagonal = sqrt(1.15 - sum(value * value for value in factor_row))
            residual = targets[i] - center
            residual -= sum(a * b for a, b in zip(factor_row, forward))
            forward.append(residual / diagonal)
            factor_row.append(diagonal)
            lower.append(factor_row)

        weights = [0.0] * len(rows)
        for i in range(len(rows) - 1, -1, -1):
            remainder = sum(lower[j][i] * weights[j] for j in range(i + 1, len(rows)))
            weights[i] = (forward[i] - remainder) / lower[i][i]

        for car in test:
            row = encode(feature_row(car))
            model_predictions.append(
                center + sum(weight * similarity(row, example)
                             for weight, example in zip(weights, rows))
            )
    elif test:
        model_predictions = [0.0] * len(test)

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
