from itertools import combinations
from math import fsum, isclose

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted edit and the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    def meets(goal, value):
        threshold = target[goal]
        return value >= threshold if goal.endswith("+") else value <= threshold

    spans = {}
    for name in features:
        if name[0].isupper():
            values = [row[name] for row in train]
            spans[name] = max(values) - min(values)

    def gap(name, value):
        old = car[name]
        if name not in spans:
            return int(value != old)
        span = spans[name]
        return abs(value - old) / span if span else int(value != old)

    alternative = min(
        (row for row in train if all(meets(goal, row[goal]) for goal in target)),
        key=lambda row: (
            fsum(gap(name, row[name]) for name in features),
            row["car_id"],
        ),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    editable = tuple(name for name in features if name in allowed_changes)
    if not editable:
        return result

    # Both the observed averages and the neighbor predictions stay within
    # the training range for each goal.
    if any(not any(meets(goal, row[goal]) for row in train) for goal in target):
        return result

    observed = {}
    edits = set()
    for row in train:
        key = tuple(row[name] for name in features)
        observed.setdefault(key, []).append(row)

        # Borrow observed values from one donor at a time, including partial edits.
        differences = tuple(
            (name, row[name]) for name in editable if row[name] != car[name]
        )
        for size in range(1, len(differences) + 1):
            edits.update(combinations(differences, size))

    def edit_rank(edit):
        return (
            fsum(allowed_changes[name] * gap(name, value) for name, value in edit),
            len(edit),
            edit,
        )

    ranked = sorted(edits, key=edit_rank)
    examples = {
        goal: train if goal == "Mpg+" else [{**row, "Mpg+": row[goal]} for row in train]
        for goal in target
    }

    # Batch predictions so guess can reuse its training summaries within each batch.
    for start in range(0, len(ranked), 32):
        batch = ranked[start:start + 32]
        viable = []
        for edit in batch:
            query = {**car, **dict(edit)}
            matches = observed.get(tuple(query[name] for name in features))
            viable.append((edit, query, matches))

        for goal in target:
            if not viable:
                break
            unknown = [query for _, query, matches in viable if matches is None]
            predictions = iter(guess(examples[goal], unknown)["mpg"] if unknown else ())
            passing = []
            for edit, query, matches in viable:
                value = (
                    next(predictions)
                    if matches is None
                    else fsum(row[goal] for row in matches) / len(matches)
                )
                if meets(goal, value) or isclose(
                    value, target[goal], rel_tol=1e-12, abs_tol=1e-12
                ):
                    passing.append((edit, query, matches))
            viable = passing

        if viable:
            result["changes"] = dict(viable[0][0])
            break

    return result
