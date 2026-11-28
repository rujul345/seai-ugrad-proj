import ezr


def flow(train, incoming, threshold=30):
    """Predict MPG and decide each car in arrival order."""
    features = ("Clndrs", "Volume", "Model", "origin")
    mpg_index = len(features)
    training_rows = [
        [car[name] for name in features] + [car["Mpg+"]]
        for car in train
    ]
    table = ezr.Tbl([[*features, "Mpg+"], *training_rows])
    decisions = []

    for car in incoming:
        predicted_mpg = 0.0
        if table.rows:
            row = ["?" if car[name] is None else car[name] for name in features]
            neighbors = sorted(
                (ezr.xdist(table, row, example), example[mpg_index])
                for example in table.rows
            )
            cutoff = neighbors[min(8, len(neighbors) - 1)][0]
            weighted_offset = 0.0
            total_weight = 0.0

            for distance, mpg in neighbors:
                if distance > cutoff:
                    break
                weight = 1.0 / (distance ** 2 + 0.0025)
                weighted_offset += weight * (mpg - threshold)
                total_weight += weight

            predicted_mpg = threshold + weighted_offset / total_weight

        decisions.append("reject" if predicted_mpg < threshold else "accept")

    return {"decisions": decisions}
