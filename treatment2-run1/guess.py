from math import sqrt
from statistics import mean


def guess(train, test):
    """train: cars, all columns known. test: cars, features only. Return
    {"mpg": [...]}: one predicted Mpg (a float) per test car, in the same
    order as test."""
    if not train:
        return {"mpg": [30.0 for _ in test]}

    mpg_column = "Mpg+"
    average_mpg = mean(car[mpg_column] for car in train)
    sample_size = min(len(train), 12)
    predictions = []

    for car in test:
        distances = []
        for index, known in enumerate(train):
            distance = (
                ((car["Volume"] - known["Volume"]) / 55.0) ** 2
                + ((car["Model"] - known["Model"]) / 3.0) ** 2
                + ((car["Clndrs"] - known["Clndrs"]) / 2.5) ** 2
                + 0.5 * (car["origin"] != known["origin"])
            )
            distances.append((distance, index))

        distances.sort()
        exact = [train[index][mpg_column]
                 for distance, index in distances if distance == 0.0]
        if exact:
            predictions.append(float(mean(exact)))
            continue

        neighbors = distances[:sample_size]
        bandwidth = max(sqrt(neighbors[-1][0]), 0.25)
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, index in neighbors:
            weight = 1.0 / (distance + (0.3 * bandwidth) ** 2)
            weighted_mpg += weight * train[index][mpg_column]
            total_weight += weight

        predictions.append(float(
            weighted_mpg / total_weight if total_weight else average_mpg
        ))

    return {"mpg": predictions}