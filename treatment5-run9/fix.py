import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted change and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[name] for name in features)
    rows = [tuple(known[name] for name in features) for known in train]
    table = ezr.Tbl([list(features), *rows])

    margins = [
        tuple(
            threshold - known[name] if name.endswith("-")
            else known[name] - threshold
            for name, threshold in target.items()
        )
        for known in train
    ]

    qualifying = [
        (ezr.xdist(table, original, row), known["car_id"])
        for known, row, row_margins in zip(train, rows, margins)
        if all(margin >= 0 for margin in row_margins)
    ]
    if qualifying:
        result["alternative_id"] = min(qualifying)[1]

    editable = [
        at for at, name in enumerate(features) if name in allowed_changes
    ]
    if not editable or any(max(column) < 0 for column in zip(*margins)):
        return result

    edit_costs = {}
    for at in editable:
        values = {row[at] for row in rows}
        span = max(values) - min(values)
        weight = allowed_changes[features[at]]
        edit_costs[at] = {
            value: (
                0.0 if value == original[at] or weight == 0
                else weight * abs(value - original[at]) / span if span
                else float("inf")
            )
            for value in values
        }

    # Try partial transfers of observed feature profiles, in increasing cost.
    candidates = {}
    for row in set(rows):
        edits = [at for at in editable if row[at] != original[at]]
        subsets = [()]
        for at in edits:
            subsets += [subset + (at,) for subset in subsets]
        for subset in subsets[1:]:
            candidate = list(original)
            for at in subset:
                candidate[at] = row[at]
            candidates[tuple(candidate)] = (
                sum(edit_costs[at][row[at]] for at in subset),
                len(subset),
            )

    if not candidates:
        return result

    # Cache the weighted feature gaps used by the neighborhood predictor.
    feature_weights = (0.5, 2.0, 1.0, 0.1)
    gaps = []
    for at, (column, weight) in enumerate(zip(table.x, feature_weights)):
        values = {row[at] for row in rows}
        values.add(original[at])
        gaps.append({
            value: [weight * ezr.gap(column, value, row[at]) ** 2 for row in rows]
            for value in values
        })

    for candidate in sorted(candidates, key=lambda row: (*candidates[row], row)):
        exact = [
            row_margins for row, row_margins in zip(rows, margins)
            if row == candidate
        ]
        if exact:
            meets_target = all(sum(column) >= 0 for column in zip(*exact))
        else:
            distances = [
                sum(parts)
                for parts in zip(*(gap[value] for gap, value in zip(gaps, candidate)))
            ]
            cutoff = sorted(distances)[min(11, len(distances) - 1)]
            neighbors = [
                (1.0 / (distance + 0.0025), row_margins)
                for distance, row_margins in zip(distances, margins)
                if distance <= cutoff
            ]
            meets_target = all(
                sum(weight * row_margins[at] for weight, row_margins in neighbors)
                >= 0
                for at in range(len(target))
            )

        if meets_target:
            result["changes"] = {
                name: value
                for name, old, value in zip(features, original, candidate)
                if value != old
            }
            break

    return result
