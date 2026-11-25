def flow(train, incoming, threshold=30):
    """Classify each incoming car against the buyer's minimum MPG."""
    def features(car):
        origin = car["origin"]
        return (
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            origin == 1,
            origin == 2,
            origin == 3,
        )

    targets = [car["Mpg+"] >= threshold for car in train]
    decisions = []
    if not targets or all(targets) or not any(targets):
        meets_threshold = targets[0] if targets else 0 >= threshold
        decision = "accept" if meets_threshold else "reject"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    inputs = [features(car) for car in train]
    baseline = sum(targets) / len(targets)
    fitted = [baseline] * len(targets)
    minimum_leaf = 5
    learning_rate = 0.08

    def grow(rows, residuals, depth):
        total = sum(residuals[row] for row in rows)
        average = total / len(rows)
        if depth == 0 or len(rows) < 2 * minimum_leaf:
            return average

        best_gain = 1e-12
        best_split = None
        for column in range(len(inputs[0])):
            ordered = sorted(rows, key=lambda row: inputs[row][column])
            left_total = 0.0
            for size, row in enumerate(ordered[:-1], start=1):
                left_total += residuals[row]
                right_size = len(rows) - size
                if size < minimum_leaf or right_size < minimum_leaf:
                    continue
                lower = inputs[row][column]
                upper = inputs[ordered[size]][column]
                if lower == upper:
                    continue

                left_mean = left_total / size
                right_mean = (total - left_total) / right_size
                gain = size * right_size / len(rows) * (left_mean - right_mean) ** 2
                if gain > best_gain:
                    best_gain = gain
                    best_split = (column, lower, ordered, size)

        if best_split is None:
            return average

        column, cutoff, ordered, size = best_split
        return (
            column,
            cutoff,
            grow(ordered[:size], residuals, depth - 1),
            grow(ordered[size:], residuals, depth - 1),
        )

    def predict_tree(tree, values):
        while isinstance(tree, tuple):
            column, cutoff, left, right = tree
            tree = left if values[column] <= cutoff else right
        return tree

    # Fit once to whether each training car met the buyer's cutoff.
    rows = list(range(len(targets)))
    trees = []
    for _ in range(100):
        residuals = [target - estimate for target, estimate in zip(targets, fitted)]
        tree = grow(rows, residuals, 3)
        trees.append(tree)
        for row, values in enumerate(inputs):
            fitted[row] += learning_rate * predict_tree(tree, values)

    for car in incoming:
        values = features(car)
        score = baseline + learning_rate * sum(
            predict_tree(tree, values) for tree in trees
        )
        decisions.append("reject" if score < 0.5 else "accept")

    return {"decisions": decisions}
