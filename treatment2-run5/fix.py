from itertools import product
from math import isclose

from guess import guess


def fix(train, car, target, allowed_changes):
    """Return the cheapest supported feature changes and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    inputs = ("Clndrs", "Volume", "Model", "origin")
    observed = {
        column: sorted({row[column] for row in train}) for column in inputs
    }
    spans = {
        column: values[-1] - values[0]
        for column, values in observed.items()
    }

    def reaches(goal, value, threshold):
        return value <= threshold if goal.endswith("-") else value >= threshold

    def normalized_gap(column, value):
        gap = abs(value - car[column])
        return gap / spans[column] if spans[column] else gap

    def alternative_distance(row):
        return sum(
            float(row[column] != car[column])
            if column == "origin"
            else normalized_gap(column, row[column])
            for column in inputs
        )

    alternative = min(
        (
            row for row in train
            if all(reaches(goal, row[goal], limit) for goal, limit in target.items())
        ),
        key=lambda row: (alternative_distance(row), row["car_id"]),
        default=None,
    )
    if alternative is not None:
        result["alternative_id"] = alternative["car_id"]

    columns = [column for column in inputs if column in allowed_changes]
    if not columns:
        return result

    examples = {}
    for goal, limit in target.items():
        best = min if goal.endswith("-") else max
        if not reaches(goal, best(row[goal] for row in train), limit):
            return result
        examples[goal] = (
            train if goal == "Mpg+"
            else [{**row, "Mpg+": row[goal]} for row in train]
        )

    options = []
    for column in columns:
        values = set(observed[column])
        values.add(car[column])
        options.append([
            (value, allowed_changes[column] * normalized_gap(column, value))
            for value in sorted(values)
        ])

    candidates = []
    for combination in product(*options):
        changes = {
            column: value
            for column, (value, _) in zip(columns, combination)
            if value != car[column]
        }
        if changes:
            cost = sum(cost for _, cost in combination)
            candidates.append((cost, changes))
    candidates.sort(key=lambda candidate: (candidate[0], len(candidate[1])))

    profiles = {}
    for row in train:
        profile = tuple(row[column] for column in inputs)
        profiles.setdefault(profile, []).append(row)

    # Exact feature matches use their observed mean. Other profiles use the
    # same neighbor model as guess, fitted separately to each requested goal.
    batch_size = 32
    for start in range(0, len(candidates), batch_size):
        batch = []
        for _, changes in candidates[start:start + batch_size]:
            query = {column: changes.get(column, car[column]) for column in inputs}
            profile = tuple(query[column] for column in inputs)
            batch.append((changes, query, profiles.get(profile)))

        for goal, limit in target.items():
            queries = [query for _, query, rows in batch if rows is None]
            estimates = iter(guess(examples[goal], queries)["mpg"] if queries else [])
            qualified = []
            for candidate in batch:
                _, _, rows = candidate
                value = (
                    next(estimates) if rows is None
                    else sum(row[goal] for row in rows) / len(rows)
                )
                if reaches(goal, value, limit) or isclose(
                    value, limit, rel_tol=1e-12, abs_tol=1e-12
                ):
                    qualified.append(candidate)
            batch = qualified
            if not batch:
                break

        if batch:
            result["changes"] = batch[0][0]
            break

    return result
