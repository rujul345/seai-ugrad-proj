from heapq import nsmallest
from statistics import mean

import ezr


def guess(train, test):
    """Return one predicted MPG float per test car, in input order.

    A prediction of at least 30 MPG meets the fuel-efficiency requirement.
    """
    features = ("Clndrs", "Volume", "Model", "origin")
    mpg_index = len(features)
    rows = [
        [car[name] for name in features] + [car["Mpg+"]]
        for car in train
    ]
    if not rows:
        return {"mpg": [0.0 for _ in test]}

    table = ezr.Tbl([(*features, "Mpg+"), *rows])
    predictions = []
    for car in test:
        query = [car[name] for name in features]
        distances = [(ezr.xdist(table, query, row), row) for row in table.rows]
        exact_matches = [row[mpg_index] for distance, row in distances if distance == 0]
        if exact_matches:
            prediction = mean(exact_matches)
        else:
            neighbors = nsmallest(7, distances, key=lambda pair: pair[0])
            weighted_mpg = sum(row[mpg_index] / distance for distance, row in neighbors)
            total_weight = sum(1 / distance for distance, _ in neighbors)
            prediction = weighted_mpg / total_weight
        predictions.append(float(prediction))

    return {"mpg": predictions}
