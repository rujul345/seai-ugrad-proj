import ezr


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    features = ["Clndrs", "Volume", "Model", "origin"]
    target = len(features)

    def feature_row(car):
        return ["?" if car[name] is None else car[name] for name in features]

    if not train:
        return {"mpg": [0.0 for _ in test]}

    rows = [feature_row(car) + [car["Mpg+"]] for car in train]
    table = ezr.Tbl([features + ["Mpg+"], *rows])
    neighbor_count = min(8, len(rows))
    mean_mpg = float(ezr.mid(table.y[0]))

    def predict(car):
        query = feature_row(car)
        known = [col for col in table.x if query[col.at] != "?"]
        if not known:
            return mean_mpg

        def squared_distance(row):
            return sum(
                (0.15 if col.txt == "origin" else 1.0)
                * ezr.gap(col, query[col.at], row[col.at]) ** 2
                for col in known
            )

        neighbors = sorted(
            (squared_distance(row), row[target]) for row in table.rows
        )
        cutoff = neighbors[neighbor_count - 1][0]
        weighted_mpg = 0.0
        total_weight = 0.0
        for distance, mpg in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.01 + distance)
            weighted_mpg += weight * mpg
            total_weight += weight
        return weighted_mpg / total_weight

    return {"mpg": [predict(car) for car in test]}
