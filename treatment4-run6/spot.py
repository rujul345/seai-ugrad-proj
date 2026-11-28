from heapq import nsmallest
from math import dist, isfinite
from statistics import mean

from guess import guess


def spot(train, test):
    """Score unusual measurements and MPG claims in the order supplied."""
    if not test:
        return {"scores": [], "flags": []}

    inputs = ("Clndrs", "Volume", "Model", "origin")
    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    scores = [0.0] * len(test)

    def valid_measurement(value):
        return value is not None and isfinite(value) and value > 0

    def upper_tail(values, floor):
        if not values:
            return floor
        ordered = sorted(values)
        return max(floor, ordered[int(0.975 * (len(ordered) - 1))])

    ranges = {}
    if train:
        for column in numeric:
            low = min(car[column] for car in train)
            high = max(car[column] for car in train)
            ranges[column] = low, high, max(high - low, 1.0)

    cylinder_counts = {car["Clndrs"] for car in train}
    complete = []
    predictable = []
    for index, car in enumerate(test):
        invalid = {
            column for column in numeric
            if not valid_measurement(car[column])
        }
        if car["origin"] not in (1, 2, 3):
            invalid.add("origin")
        if "Model" not in invalid and not (
            70 <= car["Model"] <= 82 and car["Model"] % 1 == 0
        ):
            invalid.add("Model")
        if "Clndrs" not in invalid and (
            car["Clndrs"] % 1 != 0
            or (len(train) >= 20 and car["Clndrs"] not in cylinder_counts)
        ):
            invalid.add("Clndrs")

        if invalid:
            scores[index] = 2.0

        far_outside = set()
        for column, (low, high, span) in ranges.items():
            if column in invalid:
                continue
            value = car[column]
            excess = max(low - value, value - high, 0.0)
            score = (excess / span) / 0.15
            scores[index] = max(scores[index], score)
            if score > 1.0:
                far_outside.add(column)

        if not invalid and not far_outside:
            complete.append(index)
        if "Mpg+" not in invalid and not (invalid | far_outside).intersection(inputs):
            predictable.append(index)

    if len(train) >= 4 and complete:
        # Nearby cars establish whether the measurements make sense together.
        def profile(car):
            scaled = [
                (car[column] - low) / span
                for column, (low, _, span) in ranges.items()
            ]
            return scaled + [0.2 * (car["origin"] == code) for code in (1, 2, 3)]

        def neighbor_distance(point, reference):
            return mean(nsmallest(3, (dist(point, other) for other in reference)))

        reference = [profile(car) for car in train]
        baseline = [
            neighbor_distance(point, reference[:index] + reference[index + 1:])
            for index, point in enumerate(reference)
        ]
        cutoff = upper_tail(baseline, 0.10)
        for index in complete:
            distance = neighbor_distance(profile(test[index]), reference)
            scores[index] = max(scores[index], distance / cutoff)

    if len(train) >= 2 and predictable:
        # Predict held-out training rows to measure normal MPG prediction error.
        fold_count = min(5, len(train))
        residuals = []
        for fold in range(fold_count):
            held_out = train[fold::fold_count]
            fitting = [
                car for index, car in enumerate(train) if index % fold_count != fold
            ]
            estimates = guess(fitting, held_out)["mpg"]
            residuals.extend(
                car["Mpg+"] - estimate for car, estimate in zip(held_out, estimates)
            )

        high_cutoff = upper_tail(residuals, 5.0)
        low_cutoff = upper_tail([-error for error in residuals], 5.0)
        estimates = guess(train, [test[index] for index in predictable])["mpg"]
        for index, estimate in zip(predictable, estimates):
            error = test[index]["Mpg+"] - estimate
            cutoff = high_cutoff if error >= 0 else low_cutoff
            scores[index] = max(scores[index], abs(error) / cutoff)

    return {
        "scores": [float(score) for score in scores],
        "flags": [bool(score > 1.0) for score in scores],
    }
