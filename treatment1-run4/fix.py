def fix(train, car, target, allowed_changes):
    """Find the least-cost edit supported by a qualifying training car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    inputs = ("Clndrs", "Volume", "Model", "origin")
    spans = {
        name: max(row[name] for row in train) - min(row[name] for row in train)
        for name in inputs
    }

    def meets_target(row):
        return all(
            row[name] >= threshold if name.endswith("+") else row[name] <= threshold
            for name, threshold in target.items()
        )

    best_alternative = None
    best_edit = None
    for row in train:
        if not meets_target(row):
            continue

        differences = {
            name: abs(row[name] - car[name]) / spans[name] if spans[name] else 1.0
            for name in inputs
            if row[name] != car[name]
        }
        # Treat origin as a category when comparing whole cars.
        distance = sum(
            1.0 if name == "origin" else difference
            for name, difference in differences.items()
        )
        alternative_key = (distance, row["car_id"])
        if best_alternative is None or alternative_key < best_alternative:
            best_alternative = alternative_key
            result["alternative_id"] = row["car_id"]

        # Use measured outcomes for the complete proposed input profile.
        if any(name not in allowed_changes for name in differences):
            continue

        cost = sum(
            allowed_changes[name] * difference
            for name, difference in differences.items()
        )
        edit_key = (cost, len(differences), row["car_id"])
        if best_edit is None or edit_key < best_edit:
            best_edit = edit_key
            result["changes"] = {name: row[name] for name in differences}

    return result
