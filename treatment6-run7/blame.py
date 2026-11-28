from collections import Counter

from guess import guess


def blame(train, car, direction):
    """Rank input features by their contribution to this car's predicted MPG."""
    features = ("Clndrs", "Volume", "Model", "origin")
    reference = [row for row in train if row["car_id"] != car["car_id"]]
    if not reference:
        return {"features": []}

    query = {name: car[name] for name in ("car_id", *features, "HpX")}
    queries = [query]
    replacements = []

    for feature in features:
        counts = Counter(row[feature] for row in reference)
        counts.pop(query[feature], None)
        for value, count in counts.items():
            queries.append({**query, feature: value})
            replacements.append((feature, count))

    original, *alternatives = guess(reference, queries)["mpg"]
    contributions = dict.fromkeys(features, 0.0)
    sign = 1 if direction == "good" else -1

    for (feature, count), alternative in zip(replacements, alternatives):
        contributions[feature] += sign * count * (original - alternative)

    # Each feature uses the same reference population, so the common
    # denominator can be omitted when ranking its average MPG contribution.
    ranked = sorted(features, key=contributions.__getitem__, reverse=True)
    return {
        "features": [feature for feature in ranked if contributions[feature] > 0]
    }
