from math import exp, fsum, isfinite, log
from statistics import median


def spot(train, test):
    """Score unusual measurements and MPG claims against comparable cars."""
    numeric = ("Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    positive = ("Volume", "Lbs-", "Acc+", "Mpg+")
    categories = ("Clndrs", "origin")
    columns = numeric + categories
    observed = {column: {car[column] for car in train} for column in categories}

    # Distances use relative engine size and weight, with absolute differences
    # for model year, acceleration, and MPG.
    distance_scales = (0.25, 3.0, 0.18, 3.0, 6.0)
    noise_floors = (0.07, 1.5, 0.07, 1.25, 2.5)
    category_weights = (1.25, 0.5)

    def usable(car, column):
        value = car[column]
        return (
            value is not None
            and isfinite(value)
            and (column not in positive or value > 0)
        )

    def profile(car):
        values = []
        for column in numeric:
            value = car[column]
            if not usable(car, column):
                values.append(None)
            elif column in ("Volume", "Lbs-"):
                values.append(log(value))
            else:
                values.append(value)
        return tuple(values) + tuple(car[column] for column in categories)

    training = [(car["car_id"], profile(car)) for car in train]
    ranges = []
    for index, floor in enumerate(noise_floors):
        values = sorted(
            point[index] for _, point in training if point[index] is not None
        )
        if values:
            quarter = len(values) // 4
            spread = values[-1 - quarter] - values[quarter]
            ranges.append((index, values[0], values[-1], max(floor, spread / 3)))

    def local_score(point, peers, target, floor):
        # Leave the measurement being checked out of the neighbor distance.
        predictors = [
            (index, scale)
            for index, scale in enumerate(distance_scales)
            if index != target and point[index] is not None
        ]
        neighbors = []
        for peer in peers:
            if peer[target] is None:
                continue
            distance = fsum(
                ((point[index] - peer[index]) / scale) ** 2
                for index, scale in predictors
                if peer[index] is not None
            )
            distance += fsum(
                weight
                for index, weight in enumerate(category_weights, start=len(numeric))
                if point[index] != peer[index]
            )
            neighbors.append((distance, peer[target]))

        if len(neighbors) < 5:
            return 0.0

        neighbors.sort()
        cutoff = neighbors[min(14, len(neighbors) - 1)][0]
        nearest = neighbors[0][0]
        bandwidth = max(0.35, cutoff - nearest)
        nearby = [
            (exp(-2.0 * (distance - nearest) / bandwidth), value)
            for distance, value in neighbors
            if distance <= cutoff
        ]
        total = fsum(weight for weight, _ in nearby)
        center = fsum(weight * value for weight, value in nearby) / total
        # Use a robust spread and allow more uncertainty in sparse regions.
        typical = median(value for _, value in nearby)
        spread = 1.4826 * median(abs(value - typical) for _, value in nearby)
        scale = max(floor, spread) * (1.0 + 0.25 * cutoff ** 0.5)
        return abs(point[target] - center) / scale

    scores = []
    flags = []
    for car in test:
        point = profile(car)
        peers = [
            other for car_id, other in training if car_id != car["car_id"]
        ]
        invalid = any(not usable(car, column) for column in columns)
        unseen = any(
            observed[column] and car[column] not in observed[column]
            for column in categories
        )
        score = 5.0 if invalid or unseen else 0.0

        # An isolated measurement can also be suspicious on its own.
        for index, low, high, scale in ranges:
            value = point[index]
            if value is not None:
                outside = max(0.0, low - value, value - high)
                if outside:
                    score = max(score, 2.0 + outside / scale)

        for index, floor in enumerate(noise_floors):
            if point[index] is not None:
                score = max(score, local_score(point, peers, index, floor))

        scores.append(float(score))
        flags.append(score >= 3.5)

    return {"scores": scores, "flags": flags}
