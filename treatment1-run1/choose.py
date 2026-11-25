def choose(train, candidates, budget, objective, oracle):
    """Use measured goals to select an inspected car within the test-drive budget."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("selection requires a candidate and at least one test drive")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    direction = 1 if objective == "best" else -1

    def goal_bounds(cars):
        bounds = []
        for column, maximize in goals:
            values = [car[column] for car in cars]
            low, high = min(values), max(values)
            if high > low:
                bounds.append((column, high if maximize else low, high - low))
        return bounds

    def score(car, bounds):
        return direction * sum(
            ((car[column] - ideal) / span) ** 2
            for column, ideal, span in bounds
        )

    def features(car):
        return car["Clndrs"], car["Volume"], car["Model"], car["origin"]

    bounds = goal_bounds(train) if train else []
    rows = [features(car) for car in train]
    targets = [score(car, bounds) for car in train]
    baseline = sum(targets) / len(targets) if targets else 0.0
    candidate_rows = {car["car_id"]: features(car) for car in candidates}
    predictions = dict.fromkeys(candidate_rows, baseline)
    limit = min(budget, len(candidate_rows))

    if targets and limit < len(candidate_rows):
        min_leaf = max(1, min(5, len(rows) // 10))
        learning_rate = 0.08
        fitted = [baseline] * len(rows)

        def fit_tree(members, residuals, depth):
            count = len(members)
            total = sum(residuals[i] for i in members)
            mean = total / count
            if depth == 0 or count < 2 * min_leaf:
                return mean

            best_gain = 1e-12
            split = None
            for column in range(3):
                ordered = sorted(members, key=lambda i: rows[i][column])
                left_total = 0.0
                for cut in range(1, count - min_leaf + 1):
                    left_index = ordered[cut - 1]
                    left_total += residuals[left_index]
                    low = rows[left_index][column]
                    high = rows[ordered[cut]][column]
                    if cut < min_leaf or low == high:
                        continue
                    right_count = count - cut
                    difference = left_total / cut - (total - left_total) / right_count
                    gain = difference ** 2 * cut * right_count / count
                    if gain > best_gain:
                        best_gain = gain
                        split = (column, (low + high) / 2, ordered[:cut], ordered[cut:])

            for origin in sorted({rows[i][3] for i in members}):
                left = [i for i in members if rows[i][3] == origin]
                right = [i for i in members if rows[i][3] != origin]
                if min(len(left), len(right)) < min_leaf:
                    continue
                left_total = sum(residuals[i] for i in left)
                difference = left_total / len(left) - (total - left_total) / len(right)
                gain = difference ** 2 * len(left) * len(right) / count
                if gain > best_gain:
                    best_gain = gain
                    split = (3, origin, left, right)

            if split is None:
                return mean

            column, boundary, left, right = split
            return (
                column,
                boundary,
                fit_tree(left, residuals, depth - 1),
                fit_tree(right, residuals, depth - 1),
            )

        def predict_tree(tree, row):
            while isinstance(tree, tuple):
                column, boundary, left, right = tree
                goes_left = row[column] == boundary if column == 3 else row[column] <= boundary
                tree = left if goes_left else right
            return tree

        members = list(range(len(rows)))
        for _ in range(90):
            residuals = [target - estimate for target, estimate in zip(targets, fitted)]
            tree = fit_tree(members, residuals, 3)
            if not isinstance(tree, tuple):
                break
            for i, row in enumerate(rows):
                fitted[i] += learning_rate * predict_tree(tree, row)
            for car_id, row in candidate_rows.items():
                predictions[car_id] += learning_rate * predict_tree(tree, row)

    feature_rows = rows + list(candidate_rows.values())
    spans = [
        max(row[column] for row in feature_rows) - min(row[column] for row in feature_rows)
        for column in range(3)
    ]

    def similarity(first, second):
        distance = sum(
            ((first[column] - second[column]) / span) ** 2
            for column, span in enumerate(spans)
            if span
        )
        if first[3] != second[3]:
            distance += 0.09
        return 1 / (1 + 40 * distance)

    remaining = set(candidate_rows)
    inspected_ids = []
    measured = {}
    residual_totals = dict.fromkeys(candidate_rows, 0.0)
    neighbor_weights = dict.fromkeys(candidate_rows, 0.0)
    closest = dict.fromkeys(candidate_rows, 0.0)
    exploration = 0.05 * (max(targets) - min(targets)) if targets else 1.0

    for _ in range(limit):
        # Nearby test drives adjust the estimate and reduce the exploration bonus.
        car_id = min(
            remaining,
            key=lambda i: (
                predictions[i]
                + residual_totals[i] / (2 + neighbor_weights[i])
                + exploration * closest[i],
                i,
            ),
        )
        measured[car_id] = oracle(car_id)
        inspected_ids.append(car_id)
        remaining.remove(car_id)
        residual = score(measured[car_id], bounds) - predictions[car_id]
        for other_id in remaining:
            weight = similarity(candidate_rows[car_id], candidate_rows[other_id])
            residual_totals[other_id] += weight * residual
            neighbor_weights[other_id] += weight
            closest[other_id] = max(closest[other_id], weight)

    if not train:
        bounds = goal_bounds(list(measured.values()))
    selected_id = min(
        inspected_ids,
        key=lambda i: (score(measured[i], bounds), direction * i),
    )
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
