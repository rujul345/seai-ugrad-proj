from heapq import nsmallest

import ezr


def race(train, test, baseline):
    """Return MPG predictions from the car model and the supplied baseline."""
    if not train or not test:
        model_predictions = [0.0 for _ in test]
    else:
        numeric = ("Volume", "Model", "Clndrs")
        columns = [
            ezr.adds((car[name] for car in train), ezr.Num(name))
            for name in numeric
        ]

        def features(car):
            return tuple(
                None if car[col.txt] is None else ezr.norm(col, car[col.txt])
                for col in columns
            ) + (car["origin"],)

        examples = [
            (features(car), car["car_id"], car["Mpg+"])
            for car in train
        ]

        def distance(point, peer):
            # Compare only features available for the query car.
            gap = sum(
                weight * (value - other) ** 2
                for value, other, weight in zip(point[:3], peer[:3], (2.0, 1.0, 0.5))
                if value is not None
            )
            return gap + 0.04 * (point[3] is not None and point[3] != peer[3])

        average = sum(mpg for _, _, mpg in examples) / len(examples)
        model_predictions = []
        for car in test:
            point = features(car)
            if all(value is None for value in point):
                model_predictions.append(average)
                continue

            neighbors = nsmallest(
                12,
                ((distance(point, peer), car_id, mpg) for peer, car_id, mpg in examples),
            )
            weighted_mpg = total_weight = 0.0
            for gap, _, mpg in neighbors:
                weight = 1.0 / (0.005 + gap)
                weighted_mpg += weight * mpg
                total_weight += weight
            model_predictions.append(weighted_mpg / total_weight)

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(mpg) for mpg in baseline(train, test)],
    }
