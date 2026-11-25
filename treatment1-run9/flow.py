import random


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    features = ("Clndrs", "Volume", "Model", "origin")
    origin_index = len(features) - 1
    rows = [tuple(car[name] for name in features) for car in train]
    labels = [car["Mpg+"] >= threshold for car in train]
    minimum_leaf = 3
    tree_count = 96

    def goes_left(row, feature, cutoff):
        if feature == origin_index:
            return row[feature] == cutoff
        return row[feature] <= cutoff

    def grow(indices, depth):
        count = len(indices)
        positives = sum(labels[i] for i in indices)
        probability = positives / count
        if (
            depth == 0
            or count < 2 * minimum_leaf
            or positives in (0, count)
        ):
            return probability

        best_gain = 0.0
        best_split = None
        for feature in random.sample(range(len(features)), 3):
            if feature == origin_index:
                groups = {}
                for i in indices:
                    value = rows[i][feature]
                    size, subtotal = groups.get(value, (0, 0))
                    groups[value] = size + 1, subtotal + labels[i]
                splits = [
                    (value, size, subtotal)
                    for value, (size, subtotal) in groups.items()
                ]
            else:
                ordered = sorted(indices, key=lambda i: rows[i][feature])
                splits = []
                subtotal = 0
                for size, i in enumerate(ordered[:-1], start=1):
                    subtotal += labels[i]
                    value = rows[i][feature]
                    next_value = rows[ordered[size]][feature]
                    if value < next_value:
                        splits.append(((value + next_value) / 2, size, subtotal))

            for cutoff, left_count, left_positives in splits:
                right_count = count - left_count
                if min(left_count, right_count) < minimum_leaf:
                    continue
                difference = (
                    left_positives / left_count
                    - (positives - left_positives) / right_count
                )
                gain = left_count * right_count * difference ** 2
                if gain > best_gain:
                    best_gain = gain
                    best_split = feature, cutoff

        if best_split is None:
            return probability

        feature, cutoff = best_split
        left, right = [], []
        for i in indices:
            branch = left if goes_left(rows[i], feature, cutoff) else right
            branch.append(i)
        return feature, cutoff, grow(left, depth - 1), grow(right, depth - 1)

    def predict(tree, row):
        while isinstance(tree, tuple):
            feature, cutoff, left, right = tree
            tree = left if goes_left(row, feature, cutoff) else right
        return tree

    if not rows:
        decision = "accept" if 0.0 >= threshold else "reject"
        return {"decisions": [decision for _ in incoming]}

    if all(label == labels[0] for label in labels):
        decision = "accept" if labels[0] else "reject"
        return {"decisions": [decision for _ in incoming]}

    population = range(len(rows))
    sample_size = max(1, round(0.85 * len(rows)))
    forest = [
        grow(random.sample(population, sample_size), 10)
        for _ in range(tree_count)
    ]

    decisions = []
    for car in incoming:
        row = tuple(car[name] for name in features)
        probability = sum(predict(tree, row) for tree in forest) / tree_count
        decisions.append("accept" if probability >= 0.5 else "reject")
    return {"decisions": decisions}
