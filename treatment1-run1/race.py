import math


def race(train, test, baseline):
    """Return predicted Mpg values from the model and the supplied baseline."""
    model_predictions = []

    if train and test:
        def features(car):
            return (
                math.log1p(car["Volume"]),
                car["Model"],
                car["Clndrs"],
                car["origin"],
            )

        rows = [features(car) for car in train]
        mpg = [float(car["Mpg+"]) for car in train]

        def neighbors(query, cylinder_weight, origin_weight, excluded=None):
            volume, year, cylinders, origin = query
            nearby = []
            for index, row in enumerate(rows):
                if index == excluded:
                    continue
                dv = (row[0] - volume) / 0.35
                dy = (row[1] - year) / 4.0
                dc = (row[2] - cylinders) / 2.0
                other_origin = row[3] != origin
                distance = (
                    dv * dv + dy * dy
                    + cylinder_weight * dc * dc
                    + origin_weight * other_origin
                )
                nearby.append((distance, dv, dy, mpg[index]))
            nearby.sort(key=lambda row: row[0])
            return nearby

        def estimate(nearby, count, ridge):
            # Fit a local plane in engine displacement and model year.
            # Centering the coordinates keeps the intercept at the query.
            bandwidth = max(nearby[min(count, len(nearby)) - 1][0], 0.02)
            total = sx = sy = sz = sxx = sxy = syy = sxz = syz = 0.0
            for distance, x, y, z in nearby:
                if distance > 4.0 * bandwidth:
                    break
                weight = math.exp(-2.0 * distance / bandwidth)
                total += weight
                sx += weight * x
                sy += weight * y
                sz += weight * z
                sxx += weight * x * x
                sxy += weight * x * y
                syy += weight * y * y
                sxz += weight * x * z
                syz += weight * y * z

            mx, my, mz = sx / total, sy / total, sz / total
            xx = sxx / total - mx * mx + ridge
            yy = syy / total - my * my + ridge
            xy = sxy / total - mx * my
            xz = sxz / total - mx * mz
            yz = syz / total - my * mz
            determinant = xx * yy - xy * xy
            bx = (yy * xz - xy * yz) / determinant
            by = (xx * yz - xy * xz) / determinant
            return mz - bx * mx - by * my

        if len(rows) == 1:
            model_predictions = [mpg[0] for _ in test]
        else:
            metrics = ((0.0, 0.15), (0.35, 0.15), (0.35, 0.5), (0.8, 0.3))
            fits = ((12, 0.04), (24, 0.02), (40, 0.02), (65, 0.01))
            scores = {}

            # Select smoothing parameters using only labeled training cars.
            for metric in metrics:
                errors = [0.0] * len(fits)
                for index, row in enumerate(rows):
                    nearby = neighbors(row, *metric, excluded=index)
                    for fit_index, fit in enumerate(fits):
                        error = estimate(nearby, *fit) - mpg[index]
                        errors[fit_index] += error * error
                for fit, error in zip(fits, errors):
                    scores[metric, fit] = error

            # Average the closest competitors to reduce sensitivity to
            # small differences in leave-one-out error.
            ranked = sorted(scores, key=scores.get)
            best_error = scores[ranked[0]]
            selected = [
                setting for setting in ranked[:4]
                if scores[setting] <= 1.05 * best_error
            ]

            for car in test:
                query = features(car)
                nearby_by_metric = {}
                predictions = []
                for metric, fit in selected:
                    if metric not in nearby_by_metric:
                        nearby_by_metric[metric] = neighbors(query, *metric)
                    predictions.append(estimate(nearby_by_metric[metric], *fit))
                model_predictions.append(sum(predictions) / len(predictions))
    elif test:
        model_predictions = [0.0 for _ in test]

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }