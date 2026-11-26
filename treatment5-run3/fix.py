from itertools import combinations

import ezr


def fix(train, car, target, allowed_changes):
    """Find a low-cost feature edit and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    features = ("Clndrs", "Volume", "Model", "origin")
    feature_weights = (0.35, 1.2, 0.9, 0.25)
    goals = tuple(target)
    directions = tuple(-1 if goal.endswith("-") else 1 for goal in goals)
    original = tuple(car[name] for name in features)
    rows = [tuple(other[name] for name in features) for other in train]
    spans = [max(values) - min(values) for values in zip(*rows)]
    editable = tuple(at for at, name in enumerate(features) if name in allowed_changes)
    cost_weights = tuple(allowed_changes.get(name, 1.0) for name in features)

    def cost(row, positions):
        return sum(
            cost_weights[at] * abs(row[at] - original[at]) / spans[at]
            if spans[at] else 0.0
            for at in positions
        )

    margins = [
        tuple(
            direction * (other[goal] - target[goal])
            for goal, direction in zip(goals, directions)
        )
        for other in train
    ]
    result["alternative_id"] = min(
        (
            (cost(row, range(len(features))), other["car_id"])
            for other, row, observed in zip(train, rows, margins)
            if all(margin >= 0 for margin in observed)
        ),
        default=(0.0, None),
    )[1]

    if not editable or any(
        all(observed[at] < 0 for observed in margins)
        for at in range(len(goals))
    ):
        return result

    table = ezr.Tbl([list(features), *rows])
    # Try observed substitutions, including partial edits from the same donor.
    candidates = set()
    for row in rows:
        different = tuple(at for at in editable if row[at] != original[at])
        for size in range(1, len(different) + 1):
            for positions in combinations(different, size):
                edited = list(original)
                for at in positions:
                    edited[at] = row[at]
                candidates.add((cost(edited, positions), size, tuple(edited)))

    for _, _, edited in sorted(candidates):
        neighbors = []
        for row, observed in zip(rows, margins):
            distance = sum(
                weight * ezr.gap(col, edited[col.at], row[col.at]) ** 2
                for col, weight in zip(table.x, feature_weights)
            )
            neighbors.append((distance, observed))
        neighbors.sort(key=lambda neighbor: neighbor[0])

        # Exact feature matches supply direct evidence. Otherwise estimate
        # each goal from the eight nearest cars and include boundary ties.
        cutoff = 0.0 if neighbors[0][0] == 0 else neighbors[min(7, len(rows) - 1)][0]
        predicted = [0.0] * len(goals)
        for distance, observed in neighbors:
            if distance > cutoff:
                break
            weight = 1.0 / (0.01 + distance)
            for at, margin in enumerate(observed):
                predicted[at] += weight * margin

        if all(margin >= 0 for margin in predicted):
            result["changes"] = {
                features[at]: edited[at]
                for at in editable
                if edited[at] != original[at]
            }
            break

    return result
