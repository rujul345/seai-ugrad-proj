def guess(train, test):
    """Return one MPG prediction per test car, in the original test order."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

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

    inputs = [features(car) for car in train]
    targets = [car["Mpg+"] for car in train]
    baseline = sum(targets) / len(targets)
    fitted = [baseline] * len(train)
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
                    best_split = (column, (lower + upper) / 2, ordered, size)

        if best_split is None:
            return average

        column, threshold, ordered, size = best_split
        return (
            column,
            threshold,
            grow(ordered[:size], residuals, depth - 1),
            grow(ordered[size:], residuals, depth - 1),
        )

    def predict_tree(tree, values):
        while isinstance(tree, tuple):
            column, threshold, left, right = tree
            tree = left if values[column] <= threshold else right
        return tree

    rows = list(range(len(train)))
    trees = []
    for _ in range(100):
        residuals = [target - estimate for target, estimate in zip(targets, fitted)]
        tree = grow(rows, residuals, 3)
        trees.append(tree)
        for row, values in enumerate(inputs):
            fitted[row] += learning_rate * predict_tree(tree, values)

    low, high = min(targets), max(targets)
    predictions = []
    for car in test:
        values = features(car)
        estimate = baseline + learning_rate * sum(
            predict_tree(tree, values) for tree in trees
        )
        predictions.append(float(max(low, min(high, estimate))))

    return {"mpg": predictions}
