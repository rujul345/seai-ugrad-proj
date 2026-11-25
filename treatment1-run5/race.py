def race(train, test, baseline):
    """Return model and baseline MPG predictions in the original test order."""
    model_predictions = []

    if test and not train:
        model_predictions = [0.0 for _ in test]
    elif test:
        missing = float("-inf")

        def features(car):
            numeric = tuple(
                missing if car[column] is None else car[column]
                for column in ("Clndrs", "Volume", "Model")
            )
            origin = car["origin"]
            return numeric + (origin == 1, origin == 2, origin == 3)

        inputs = [features(car) for car in train]
        targets = [float(car["Mpg+"]) for car in train]
        mean_mpg = sum(targets) / len(targets)
        fitted = [mean_mpg] * len(train)
        minimum_leaf = min(5, max(1, len(train) // 15))
        learning_rate = 0.08

        def grow(rows, residuals, depth):
            count = len(rows)
            total = sum(residuals[row] for row in rows)
            average = total / count
            if depth == 0 or count < 2 * minimum_leaf:
                return average

            best_gain = 1e-12
            best_split = None
            for column in range(len(inputs[0])):
                ordered = sorted(rows, key=lambda row: inputs[row][column])
                left_total = 0.0
                for size, row in enumerate(ordered[:-1], start=1):
                    left_total += residuals[row]
                    right_size = count - size
                    if size < minimum_leaf or right_size < minimum_leaf:
                        continue

                    lower = inputs[row][column]
                    upper = inputs[ordered[size]][column]
                    if lower == upper:
                        continue

                    left_mean = left_total / size
                    right_mean = (total - left_total) / right_size
                    gain = size * right_size / count * (left_mean - right_mean) ** 2
                    if gain > best_gain:
                        cutoff = lower if lower == missing else (lower + upper) / 2
                        best_gain = gain
                        best_split = column, cutoff, ordered, size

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

        rows = list(range(len(train)))
        trees = []
        for _ in range(100):
            residuals = [
                target - estimate for target, estimate in zip(targets, fitted)
            ]
            tree = grow(rows, residuals, 3)
            trees.append(tree)
            for row, values in enumerate(inputs):
                fitted[row] += learning_rate * predict_tree(tree, values)

        low, high = min(targets), max(targets)
        for car in test:
            values = features(car)
            estimate = mean_mpg + learning_rate * sum(
                predict_tree(tree, values) for tree in trees
            )
            model_predictions.append(float(max(low, min(high, estimate))))

    return {
        "model_predictions": model_predictions,
        "baseline_predictions": [float(value) for value in baseline(train, test)],
    }
