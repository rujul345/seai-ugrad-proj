from math import log

import ezr


def race(train, test, baseline):
    """Return model and baseline MPG predictions in test order."""
    model_predictions = []
    if not train:
        model_predictions = [0.0] * len(test)
    elif test:
        features = ("Clndrs", "Volume", "Model", "origin")
        rows = [
            (*[car[name] for name in features], float(car["Mpg+"]))
            for car in train
        ]
        # MPG varies more sharply with displacement among smaller engines.
        log_volumes = [log(max(1.0, row[1])) for row in rows]
        volume_scale = max(ezr.div(ezr.adds(log_volumes)), 0.2)
        year_scale = max(ezr.div(ezr.adds(row[2] for row in rows)), 1.0)

        for car in test:
            cylinders, volume, year, origin = (car[name] for name in features)
            log_volume = None if volume is None else log(max(1.0, volume))
            neighbors = []
            for row, example_volume in zip(rows, log_volumes):
                x = (
                    0.0 if log_volume is None
                    else (example_volume - log_volume) / volume_scale
                )
                y = 0.0 if year is None else (row[2] - year) / year_scale
                distance = (
                    2.0 * x * x + y * y
                    + 0.35 * (cylinders is not None and row[0] != cylinders)
                    + 0.25 * (origin is not None and row[3] != origin)
                )
                neighbors.append((distance, x, y, row[4]))

            neighbors.sort(key=lambda neighbor: neighbor[0])
            cutoff = neighbors[min(23, len(neighbors) - 1)][0]
            bandwidth = max(0.15, cutoff)
            nearby = [
                ((1.0 + distance / bandwidth) ** -2, x, y, mpg)
                for distance, x, y, mpg in neighbors
                if distance <= cutoff
            ]
            total = sum(weight for weight, _, _, _ in nearby)
            mean_x = sum(w * x for w, x, _, _ in nearby) / total
            mean_y = sum(w * y for w, _, y, _ in nearby) / total
            mean_mpg = sum(w * mpg for w, _, _, mpg in nearby) / total

            # Fit local displacement and year slopes with ridge shrinkage.
            # Centering leaves the local intercept unpenalized.
            xx = yy = 0.04 * total
            xy = x_mpg = y_mpg = 0.0
            for weight, x, y, mpg in nearby:
                dx, dy, residual = x - mean_x, y - mean_y, mpg - mean_mpg
                xx += weight * dx * dx
                yy += weight * dy * dy
                xy += weight * dx * dy
                x_mpg += weight * dx * residual
                y_mpg += weight * dy * residual

            determinant = xx * yy - xy * xy
            volume_slope = (yy * x_mpg - xy * y_mpg) / determinant
            year_slope = (xx * y_mpg - xy * x_mpg) / determinant
            model_predictions.append(
                mean_mpg - volume_slope * mean_x - year_slope * mean_y
            )

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }
