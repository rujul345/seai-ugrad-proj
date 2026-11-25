def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    decisions = []
    if not train:
        decision = "reject" if 0.0 < threshold else "accept"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    targets = [float(car["Mpg+"] >= threshold) for car in train]
    baseline = sum(targets) / len(targets)
    if baseline == 0.0 or baseline == 1.0:
        decision = "accept" if baseline == 1.0 else "reject"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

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
    indices = list(range(len(rows)))
    min_leaf = max(1, min(5, len(rows) // 10))
    learning_rate = 0.06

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
                    best_split = (column, left_value, ordered, cut)
                    best_split = (column, (left_value + right_value) / 2, ordered, cut)

        if best_split is None:
            return mean

        column, boundary, ordered, cut = best_split
        return (
            column,
            boundary,
            fit_tree(ordered[:cut], residuals, depth - 1),
            fit_tree(ordered[cut:], residuals, depth - 1),
        )

    def predict_tree(tree, row):
        while isinstance(tree, tuple):
            column, boundary, left, right = tree
            tree = left if row[column] <= boundary else right
        return tree

    # Fit once to the buyer's pass/fail labels before consuming the stream.
    estimates = [baseline] * len(rows)
    trees = []
    for _ in range(120):
        residuals = [target - estimate for target, estimate in zip(targets, estimates)]
        tree = fit_tree(indices, residuals, depth=3)
        if not isinstance(tree, tuple):
            break
        trees.append(tree)
        for i, row in enumerate(rows):
            estimates[i] += learning_rate * predict_tree(tree, row)

    for car in incoming:
        row = features(car)
        estimate = baseline
        for tree in trees:
            estimate += learning_rate * predict_tree(tree, row)
        decisions.append("accept" if estimate >= 0.5 else "reject")

    return {"decisions": decisions}
