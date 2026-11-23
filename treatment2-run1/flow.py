def flow(train, incoming, threshold=30):
    numeric = ("Clndrs", "Volume", "Model")
    training = list(train)
    ranges = {}
    for column in numeric:
        values = [car[column] for car in training]
        ranges[column] = (max(values) - min(values) or 1) if values else 1

    decisions = []
    for car in incoming:
        neighbors = []
        exact_mpg = []
        for known in training:
            distance = sum(
                ((car[column] - known[column]) / ranges[column]) ** 2
                for column in numeric
            )
            distance += car["origin"] != known["origin"]
            mpg = known["Mpg+"]
            if distance == 0:
                exact_mpg.append(mpg)
            else:
                neighbors.append((distance, mpg))

        if exact_mpg:
            estimate = sum(exact_mpg) / len(exact_mpg)
        elif neighbors:
            neighbors.sort(key=lambda neighbor: neighbor[0])
            closest = neighbors[:7]
            estimate = (
                sum(mpg / distance for distance, mpg in closest)
                / sum(1 / distance for distance, _ in closest)
            )
        else:
            estimate = threshold

        decisions.append("reject" if estimate < threshold else "accept")

    return {"decisions": decisions}