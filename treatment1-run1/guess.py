def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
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

    rows = [features(car) for car in train]
    targets = [car["Mpg+"] for car in train]
    baseline = sum(targets) / len(targets)
    low, high = min(targets), max(targets)
    predictions = [baseline] * len(targets)
    test_rows = [features(car) for car in test]
    estimates = [baseline] * len(test_rows)
    min_leaf = max(1, min(5, len(rows) // 10))
    learning_rate = 0.06
    indices = list(range(len(rows)))

    def fit_tree(members, residuals, depth):
        count = len(members)
        total = sum(residuals[i] for i in members)
        mean = total / count
        if depth == 0 or count < 2 * min_leaf:
            return mean

        best_score = total * mean
        best_split = None
        for column in range(len(rows[0])):
            ordered = sorted(members, key=lambda i: rows[i][column])
            left_total = 0.0
            for cut in range(1, count - min_leaf + 1):
                left_index = ordered[cut - 1]
                left_total += residuals[left_index]
                left_value = rows[left_index][column]
                right_value = rows[ordered[cut]][column]
                if cut < min_leaf or left_value == right_value:
                    continue

                right_total = total - left_total
                score = left_total ** 2 / cut + right_total ** 2 / (count - cut)
                if score > best_score + 1e-10:
                    best_score = score
                    best_split = (column, (left_value + right_value) / 2, ordered, cut)

        if best_split is None:
            return mean

        column, threshold, ordered, cut = best_split
        return (
            column,
            threshold,
            fit_tree(ordered[:cut], residuals, depth - 1),
            fit_tree(ordered[cut:], residuals, depth - 1),
        )

    def predict_tree(tree, row):
        while isinstance(tree, tuple):
            column, threshold, left, right = tree
            tree = left if row[column] <= threshold else right
        return tree

    for _ in range(120):
        residuals = [target - prediction for target, prediction in zip(targets, predictions)]
        tree = fit_tree(indices, residuals, depth=3)
        if not isinstance(tree, tuple):
            break

        for i, row in enumerate(rows):
            predictions[i] += learning_rate * predict_tree(tree, row)
        for i, row in enumerate(test_rows):
            estimates[i] += learning_rate * predict_tree(tree, row)

    return {"mpg": [float(max(low, min(high, estimate))) for estimate in estimates]}
