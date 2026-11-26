import random


def guess(train, test):
    """Return one predicted MPG per test car, in the same order as test."""
    if not test:
        return {"mpg": []}
    if not train:
        return {"mpg": [0.0] * len(test)}

    columns = ("Clndrs", "Volume", "Model", "origin")
    features = [tuple(car[column] for column in columns) for car in train]
    targets = [float(car["Mpg+"]) for car in train]
    test_features = [tuple(car[column] for column in columns) for car in test]

    # Each candidate contains the training rows that its split sends left.
    candidates = []
    for feature in range(len(columns)):
        values = sorted({row[feature] for row in features})
        if feature == 3:
            splits = values if len(values) > 1 else []
        else:
            splits = [(low + high) / 2 for low, high in zip(values, values[1:])]

        feature_candidates = []
        for split in splits:
            goes_left = tuple(
                row[feature] == split if feature == 3 else row[feature] <= split
                for row in features
            )
            feature_candidates.append((split, goes_left))
        candidates.append(feature_candidates)

    min_leaf = 4

    def grow(rows, depth):
        count = len(rows)
        total = sum(targets[index] for index in rows)
        mean = total / count
        if count < 2 * min_leaf or depth == 9:
            return mean

        best_gain = 0.0
        best_split = None
        for feature in random.sample(range(len(columns)), 3):
            for split, goes_left in candidates[feature]:
                left_count = 0
                left_total = 0.0
                for index in rows:
                    if goes_left[index]:
                        left_count += 1
                        left_total += targets[index]

                right_count = count - left_count
                if min(left_count, right_count) < min_leaf:
                    continue

                # The reduction in squared error comes from the gap in means.
                difference = left_total / left_count - (
                    total - left_total
                ) / right_count
                gain = left_count * right_count * difference ** 2 / count
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, split, goes_left)

        if best_split is None:
            return mean

        feature, split, goes_left = best_split
        left = [index for index in rows if goes_left[index]]
        right = [index for index in rows if not goes_left[index]]
        return (feature, split, grow(left, depth + 1), grow(right, depth + 1))

    def predict(tree, row):
        while isinstance(tree, tuple):
            feature, split, left, right = tree
            goes_left = row[feature] == split if feature == 3 else row[feature] <= split
            tree = left if goes_left else right
        return tree

    # Averaging trees reduces the effect of any single training sample.
    tree_count = 96
    totals = [0.0] * len(test_features)
    population = range(len(train))
    for _ in range(tree_count):
        tree = grow(random.choices(population, k=len(train)), 0)
        for index, row in enumerate(test_features):
            totals[index] += predict(tree, row)

    return {"mpg": [total / tree_count for total in totals]}
