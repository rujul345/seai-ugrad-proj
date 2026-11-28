from math import exp, log1p

import ezr


def race(train, test, baseline):
    """Return the model's and baseline's MPG predictions in test order."""
    predictions = []

    if test and train:
        volumes = [log1p(car["Volume"]) for car in train]
        volume_scale = max(0.08, 0.25 * ezr.div(ezr.adds(volumes)))
        rows = [
            (volume, car["Model"], car["Clndrs"], car["origin"], car["Mpg+"])
            for volume, car in zip(volumes, train)
        ]
        low = min(row[-1] for row in rows)
        high = max(row[-1] for row in rows)
        neighbor_index = min(11, len(rows) - 1)

        for car in test:
            volume = car["Volume"]
            year = car["Model"]
            cylinders = car["Clndrs"]
            origin = car["origin"]
            log_volume = log1p(volume) if volume is not None else None
            neighbors = []

            for other_volume, other_year, other_cylinders, other_origin, mpg in rows:
                size_gap = (
                    (other_volume - log_volume) / volume_scale
                    if log_volume is not None else 0.0
                )
                year_gap = (other_year - year) / 2.0 if year is not None else 0.0
                cylinder_gap = (
                    (other_cylinders - cylinders) / 2.0
                    if cylinders is not None else 0.0
                )
                origin_gap = origin is not None and origin != other_origin
                distance = (
                    size_gap ** 2 + year_gap ** 2
                    + 0.75 * cylinder_gap ** 2 + 0.5 * origin_gap
                )
                neighbors.append((distance, size_gap, year_gap, mpg))

            neighbors.sort(key=lambda row: row[0])
            bandwidth = max(0.5, neighbors[neighbor_index][0])
            total_weight = mean_size = mean_year = mean_mpg = 0.0
            weighted = []
            for distance, size_gap, year_gap, mpg in neighbors:
                if distance > 6.0 * bandwidth:
                    break
                weight = exp(-1.5 * distance / bandwidth)
                weighted.append((weight, size_gap, year_gap, mpg))
                total_weight += weight
                mean_size += weight * size_gap
                mean_year += weight * year_gap
                mean_mpg += weight * mpg

            mean_size /= total_weight
            mean_year /= total_weight
            mean_mpg /= total_weight

            # Fit local slopes for engine size and year, shrinking them in
            # neighborhoods with little variation or few distinct cars.
            size_var = year_var = 0.25 * total_weight
            size_year = size_mpg = year_mpg = 0.0
            for weight, size_gap, year_gap, mpg in weighted:
                size_delta = size_gap - mean_size
                year_delta = year_gap - mean_year
                mpg_delta = mpg - mean_mpg
                size_var += weight * size_delta ** 2
                year_var += weight * year_delta ** 2
                size_year += weight * size_delta * year_delta
                size_mpg += weight * size_delta * mpg_delta
                year_mpg += weight * year_delta * mpg_delta

            determinant = size_var * year_var - size_year ** 2
            size_slope = (year_var * size_mpg - size_year * year_mpg) / determinant
            year_slope = (size_var * year_mpg - size_year * size_mpg) / determinant
            prediction = mean_mpg - size_slope * mean_size - year_slope * mean_year
            predictions.append(float(max(low, min(high, prediction))))
    elif test:
        predictions = [0.0] * len(test)

    return {
        "model_predictions": predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
