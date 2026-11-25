def choose(train, candidates, budget, objective, oracle):
    """Prioritize test drives using training data and select by measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if not candidates or budget < 1:
        raise ValueError("selection requires a candidate and a positive budget")

    goals = ("Lbs-", "Acc+", "Mpg+")
    direction = 1 if objective == "best" else -1
    drive_count = min(budget, len(candidates))

    def goal_scales(rows):
        scales = []
        for goal in goals:
            low = min(row[goal] for row in rows)
            high = max(row[goal] for row in rows)
            if high > low:
                ideal = low if goal.endswith("-") else high
                scales.append((goal, ideal, high - low))
        return scales

    def score(row, scales):
        return sum(
            ((row[goal] - ideal) / span) ** 2
            for goal, ideal, span in scales
        )

    def features(row):
        numeric = tuple(
            float("-inf") if row[column] is None else row[column]
            for column in ("Clndrs", "Volume", "Model")
        )
        origin = row["origin"]
        return numeric + (origin == 1, origin == 2, origin == 3)

    scales = goal_scales(train) if train else []
    ordered = sorted(candidates, key=lambda row: direction * row["car_id"])

    if scales and drive_count < len(candidates):
        inputs = [features(row) for row in train]
        targets = [score(row, scales) for row in train]
        baseline = sum(targets) / len(targets)
        fitted = [baseline] * len(train)
        rows = list(range(len(train)))
        minimum_leaf = min(5, max(1, len(train) // 15))
        learning_rate = 0.08
        trees = []

        def grow(indices, residuals, depth):
            count = len(indices)
            total = sum(residuals[index] for index in indices)
            average = total / count
            if depth == 0 or count < 2 * minimum_leaf:
                return average

            best_gain = 1e-12
            best_split = None
            for column in range(len(inputs[0])):
                ranked = sorted(indices, key=lambda index: inputs[index][column])
                left_total = 0.0
                for size in range(1, count):
                    left_index = ranked[size - 1]
                    left_total += residuals[left_index]
                    right_size = count - size
                    if size < minimum_leaf or right_size < minimum_leaf:
                        continue

                    lower = inputs[left_index][column]
                    upper = inputs[ranked[size]][column]
                    if lower == upper:
                        continue

                    left_mean = left_total / size
                    right_mean = (total - left_total) / right_size
                    gain = size * right_size / count * (left_mean - right_mean) ** 2
                    if gain > best_gain:
                        cutoff = lower if lower == float("-inf") else (lower + upper) / 2
                        best_gain = gain
                        best_split = column, cutoff, ranked, size

            if best_split is None:
                return average

            column, cutoff, ranked, size = best_split
            return (
                column,
                cutoff,
                grow(ranked[:size], residuals, depth - 1),
                grow(ranked[size:], residuals, depth - 1),
            )

        def predict_tree(tree, values):
            while isinstance(tree, tuple):
                column, cutoff, left, right = tree
                tree = left if values[column] <= cutoff else right
            return tree

        for _ in range(100):
            residuals = [target - estimate for target, estimate in zip(targets, fitted)]
            tree = grow(rows, residuals, 3)
            trees.append(tree)
            for index, values in enumerate(inputs):
                fitted[index] += learning_rate * predict_tree(tree, values)

        def predicted_score(row):
            values = features(row)
            return baseline + learning_rate * sum(
                predict_tree(tree, values) for tree in trees
            )

        ordered.sort(key=lambda row: direction * predicted_score(row))

    inspected_ids = []
    measured = []
    for row in ordered[:drive_count]:
        car_id = row["car_id"]
        results = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append({goal: results[goal] for goal in goals})

    if not train:
        scales = goal_scales(measured)

    selected = min(
        range(drive_count),
        key=lambda index: (
            direction * score(measured[index], scales),
            direction * inspected_ids[index],
        ),
    )
    return {"selected_id": inspected_ids[selected], "inspected_ids": inspected_ids}
