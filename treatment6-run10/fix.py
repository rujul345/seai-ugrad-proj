from itertools import combinations

from guess import guess


def fix(train, car, target, allowed_changes):
    """Suggest a low-cost feature change and find the closest qualifying car."""
    features = ("Clndrs", "Volume", "Model", "origin")
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    def meets(values):
        return all(
            values[name] <= threshold if name.endswith("-")
            else values[name] >= threshold
            for name, threshold in target.items()
        )

    original = tuple(car[name] for name in features)
    profiles = [tuple(row[name] for name in features) for row in train]
    spans = tuple(max(values) - min(values) for values in zip(*profiles))

    def gap(index, value):
        difference = abs(value - original[index])
        # A constant column has no in-range edit, but can still differ
        # between the query car and an alternative.
        return difference / spans[index] if spans[index] else float(bool(difference))

    qualifying = [
        (row, profile)
        for row, profile in zip(train, profiles)
        if meets(row)
    ]
    if qualifying:
        nearest, _ = min(
            qualifying,
            key=lambda item: (
                sum(gap(i, value) for i, value in enumerate(item[1])),
                item[0]["car_id"],
            ),
        )
        result["alternative_id"] = nearest["car_id"]

    editable = tuple(i for i, name in enumerate(features) if name in allowed_changes)
    if not editable:
        return result

    def changes(profile):
        return {
            features[i]: profile[i]
            for i in editable
            if profile[i] != original[i]
        }

    def cost(profile):
        return sum(allowed_changes[features[i]] * gap(i, profile[i]) for i in editable)

    observed = set(profiles)
    proven = {profile for _, profile in qualifying}
    candidates = set()
    for donor in profiles:
        different = [i for i in editable if donor[i] != original[i]]
        for size in range(1, len(different) + 1):
            for subset in combinations(different, size):
                profile = list(original)
                for i in subset:
                    profile[i] = donor[i]
                candidates.add(tuple(profile))

    ranked = sorted(
        candidates,
        key=lambda profile: (
            cost(profile),
            profile not in proven,
            len(changes(profile)),
            profile,
        ),
    )

    # An observed configuration supplies direct evidence. Estimate the
    # requested goals for unobserved combinations with the existing regressor.
    pending = []
    for profile in ranked:
        if profile in proven:
            result["changes"] = changes(profile)
            break
        if profile not in observed:
            pending.append(profile)

    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference or not pending:
        return result

    for name, threshold in target.items():
        values = [row[name] for row in reference]
        if name.endswith("-") and min(values) > threshold:
            return result
        if name.endswith("+") and max(values) < threshold:
            return result

    examples = {
        name: reference if name == "Mpg+"
        else [{**row, "Mpg+": row[name]} for row in reference]
        for name in target
    }
    for start in range(0, len(pending), 32):
        batch = pending[start:start + 32]
        queries = [dict(zip(features, profile)) for profile in batch]
        predictions = {
            name: guess(rows, queries)["mpg"]
            for name, rows in examples.items()
        }
        for index, profile in enumerate(batch):
            if meets({name: values[index] for name, values in predictions.items()}):
                result["changes"] = changes(profile)
                return result

    return result
