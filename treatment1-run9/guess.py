import random


def guess(train, test):
    """Predict one MPG value per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0 for _ in test]}

    features = ("Clndrs", "Volume", "Model", "origin")
    origin_index = features.index("origin")
    rows = [tuple(car[name] for name in features) for car in train]
    targets = [float(car["Mpg+"]) for car in train]
    test_rows = [tuple(car[name] for name in features) for car in test]
    minimum_leaf = 3

    def grow(indices, depth):
        count = len(indices)
        total = sum(targets[i] for i in indices)
        mean = total / count
        if count < 2 * minimum_leaf or depth == 0:
            return mean

        best_gain = 0.0
        best_split = None
        candidates = random.sample(range(len(features)), 3)
        for feature in candidates:
            if feature == origin_index:
                groups = {}
                for i in indices:
                    value = rows[i][feature]
                    size, subtotal = groups.get(value, (0, 0.0))
                    groups[value] = (size + 1, subtotal + targets[i])
                splits = (
                    (value, size, subtotal)
                    for value, (size, subtotal) in groups.items()
                )
            else:
                ordered = sorted(indices, key=lambda i: rows[i][feature])
                splits = []
                subtotal = 0.0
                for position, i in enumerate(ordered[:-1], start=1):
                    subtotal += targets[i]
                    value = rows[i][feature]
                    next_value = rows[ordered[position]][feature]
                    if value < next_value:
                        splits.append(((value + next_value) / 2, position, subtotal))

            for cutoff, left_count, left_total in splits:
                right_count = count - left_count
                if min(left_count, right_count) < minimum_leaf:
                    continue
                difference = left_total / left_count - (total - left_total) / right_count
                gain = left_count * right_count * difference ** 2
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, cutoff)

        if best_split is None:
            return mean

        feature, cutoff = best_split
        left, right = [], []
        for i in indices:
            branch = left if goes_left(rows[i], feature, cutoff) else right
            branch.append(i)
        return feature, cutoff, grow(left, depth - 1), grow(right, depth - 1)

    def goes_left(row, feature, cutoff):
        if feature == origin_index:
            return row[feature] == cutoff
        return row[feature] <= cutoff

    def predict(tree, row):
        while isinstance(tree, tuple):
            feature, cutoff, left, right = tree
            tree = left if goes_left(row, feature, cutoff) else right
        return tree

    population = range(len(rows))
    sample_size = max(1, round(0.85 * len(rows)))
    forest = [grow(random.sample(population, sample_size), 10) for _ in range(96)]
    return {
        "mpg": [sum(predict(tree, row) for tree in forest) / len(forest) for row in test_rows]
    }
