from math import log

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    predictions = []
    if test and not train:
        predictions = [30.0] * len(test)
    elif test:
        rows = [
            (
                car["Clndrs"],
                log(car["Volume"]),
                car["Model"],
                car["origin"],
                car["Mpg+"],
            )
            for car in train
        ]
        table = ezr.Tbl(
            [("Clndrs", "LogVolume", "Model", "origin", "Mpg+"), *rows]
        )
        volume_scale = max(table.cols[1].sd, 0.1)
        year_scale = max(table.cols[2].sd, 1.0)
        low = min(row[4] for row in rows)
        high = max(row[4] for row in rows)

        for car in test:
            volume = log(car["Volume"])
            year = car["Model"]
            cylinders = car["Clndrs"]
            origin = car["origin"]
            neighbors = []
            for ref_cylinders, ref_volume, ref_year, ref_origin, mpg in rows:
                dx = (ref_volume - volume) / volume_scale
                dy = (ref_year - year) / year_scale
                distance = (
                    2.0 * dx**2
                    + dy**2
                    + 0.12 * (ref_cylinders != cylinders)
                    + 0.08 * (ref_origin != origin)
                )
                neighbors.append((distance, dx, dy, mpg))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            cutoff = neighbors[min(15, len(neighbors) - 1)][0]
            nearby = [
                (1.0 / (0.035 + distance), dx, dy, mpg)
                for distance, dx, dy, mpg in neighbors
                if distance <= cutoff
            ]

            total = sum(weight for weight, _, _, _ in nearby)
            mean_x = sum(weight * dx for weight, dx, _, _ in nearby) / total
            mean_y = sum(weight * dy for weight, _, dy, _ in nearby) / total
            mean_mpg = sum(weight * mpg for weight, _, _, mpg in nearby) / total

            # Fit a local plane with slope regularization for sparse neighborhoods.
            xx = yy = 0.025 * total
            xy = x_mpg = y_mpg = 0.0
            for weight, dx, dy, mpg in nearby:
                x = dx - mean_x
                y = dy - mean_y
                residual = mpg - mean_mpg
                xx += weight * x * x
                yy += weight * y * y
                xy += weight * x * y
                x_mpg += weight * x * residual
                y_mpg += weight * y * residual

            determinant = xx * yy - xy * xy
            volume_slope = (yy * x_mpg - xy * y_mpg) / determinant
            year_slope = (xx * y_mpg - xy * x_mpg) / determinant
            prediction = mean_mpg - volume_slope * mean_x - year_slope * mean_y
            predictions.append(float(max(low, min(high, prediction))))

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
