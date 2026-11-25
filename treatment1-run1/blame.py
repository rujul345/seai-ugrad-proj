from math import fsum


def blame(train, car, direction):
    """Rank input features by how much they push predicted MPG in the given direction."""
    if not train:
        return {"features": []}

    columns = ("Clndrs", "Volume", "Model", "origin")
    category_column = len(columns) - 1
    rows = [tuple(example[column] for column in columns) for example in train]
    target_row = tuple(car[column] for column in columns)
    targets = [example["Mpg+"] for example in train]
    baseline = fsum(targets) / len(targets)
    fitted = [baseline] * len(rows)
    min_leaf = max(1, min(5, len(rows) // 10))
    learning_rate = 0.06

    def goes_left(column, value, boundary):
        if column == category_column:
            return value == boundary
        return value <= boundary

    def fit_tree(members, residuals, depth):
        count = len(members)
        total = fsum(residuals[i] for i in members)
        mean = total / count
        if depth == 0 or count < 2 * min_leaf:
            return mean

        best_gain = 1e-10
        best_split = None
        for column in range(category_column):
            ordered = sorted(members, key=lambda i: rows[i][column])
            left_total = 0.0
            for cut in range(1, count - min_leaf + 1):
                left_index = ordered[cut - 1]
                left_total += residuals[left_index]
                left_value = rows[left_index][column]
                right_value = rows[ordered[cut]][column]
                if cut < min_leaf or left_value == right_value:
                    continue
                difference = left_total / cut - (total - left_total) / (count - cut)
                gain = difference ** 2 * cut * (count - cut) / count
                if gain > best_gain:
                    best_gain = gain
                    best_split = (
                        column,
                        (left_value + right_value) / 2,
                        ordered[:cut],
                        ordered[cut:],
                    )

        groups = {}
        for i in members:
            groups.setdefault(rows[i][category_column], []).append(i)
        for category in sorted(groups):
            left = groups[category]
            left_count = len(left)
            right_count = count - left_count
            if min(left_count, right_count) < min_leaf:
                continue
            left_total = fsum(residuals[i] for i in left)
            difference = left_total / left_count - (total - left_total) / right_count
            gain = difference ** 2 * left_count * right_count / count
            if gain > best_gain:
                best_gain = gain
                right = [i for i in members if rows[i][category_column] != category]
                best_split = (category_column, category, left, right)

        if best_split is None:
            return mean

        column, boundary, left, right = best_split
        return (
            column,
            boundary,
            fit_tree(left, residuals, depth - 1),
            fit_tree(right, residuals, depth - 1),
        )

    def predict_tree(tree, row):
        while isinstance(tree, tuple):
            column, boundary, left, right = tree
            tree = left if goes_left(column, row[column], boundary) else right
        return tree

    trees = []
    members = list(range(len(rows)))
    for _ in range(120):
        residuals = [actual - estimate for actual, estimate in zip(targets, fitted)]
        tree = fit_tree(members, residuals, depth=3)
        if not isinstance(tree, tuple):
            break
        trees.append(tree)
        for i, row in enumerate(rows):
            fitted[i] += learning_rate * predict_tree(tree, row)

    if not trees:
        return {"features": []}

    # For each subset, fix those features to the car's values and average over
    # training rows for the remaining features. Keep those remaining values together.
    feature_count = len(columns)
    subset_count = 1 << feature_count
    subset_values = []
    for mask in range(subset_count):
        fixed = [bool(mask & (1 << i)) for i in range(feature_count)]
        hybrids = (
            tuple(target_row[i] if fixed[i] else row[i] for i in range(feature_count))
            for row in rows
        )
        # The constant baseline cancels from every contribution.
        subset_values.append(
            learning_rate
            * fsum(fsum(predict_tree(tree, row) for tree in trees) for row in hybrids)
            / len(rows)
        )

    # Exact Shapley weights for subsets of size 0, 1, 2, and 3.
    weights = (0.25, 1 / 12, 1 / 12, 0.25)
    subset_sizes = [bin(mask).count("1") for mask in range(subset_count)]
    sign = -1 if direction == "poor" else 1
    scores = []
    for i in range(feature_count):
        bit = 1 << i
        contribution = fsum(
            weights[subset_sizes[mask]] * (subset_values[mask | bit] - subset_values[mask])
            for mask in range(subset_count)
            if not mask & bit
        )
        scores.append(sign * contribution)

    ranked = sorted(range(feature_count), key=lambda i: (-scores[i], i))
    return {"features": [columns[i] for i in ranked if scores[i] > 1e-9]}
