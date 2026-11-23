from math import isfinite, sqrt
from statistics import median


_COLUMNS = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
_DISCRETE = {"Clndrs", "Model", "origin"}


def _number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def _quantile(values, fraction):
    position = fraction * (len(values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(values) - 1)
    return values[lower] + (position - lower) * (values[upper] - values[lower])


def _profiles(rows):
    profiles = []
    for index, column in enumerate(_COLUMNS):
        values = sorted(row[index] for row in rows if _number(row[index]))
        if not values:
            profiles.append((set(), 0.0, 0.0, 1.0))
            continue

        low = float(values[0])
        high = float(values[-1])
        span = _quantile(values, 0.9) - _quantile(values, 0.1)
        scale = max(span, 0.1 * (high - low), 0.01 * abs(median(values)), 0.001)
        levels = set(values) if column in _DISCRETE else set()
        profiles.append((levels, low, high, scale))
    return profiles


def _differences(row, reference, profiles):
    differences = []
    for index, (value, known) in enumerate(zip(row, reference)):
        if not _number(value) or not _number(known):
            differences.append(1.0)
        elif _COLUMNS[index] == "origin":
            differences.append(float(value != known))
        else:
            scale = profiles[index][3]
            differences.append(min(abs(value - known) / scale, 1.0) ** 2)
    return differences


def _local_score(value, neighbors, scale):
    center = median(neighbors)
    spread = 1.4826 * median(abs(known - center) for known in neighbors)
    return abs(value - center) / max(spread, 0.08 * scale)


def _score(row, references, profiles, exclude=None):
    if any(not _number(value) for value in row):
        return 100.0

    distances = []
    for index, reference in enumerate(references):
        if index == exclude:
            continue
        parts = _differences(row, reference, profiles)
        distances.append((sum(parts), parts, reference))

    scores = []
    for index, value in enumerate(row):
        column = _COLUMNS[index]
        levels, low, high, scale = profiles[index]
        if levels and value not in levels:
            if column == "origin":
                scores.append(12.0)
            else:
                gap = min(abs(value - known) for known in levels)
                scores.append(6.0 + min(gap / scale, 100.0))

        if column == "origin":
            continue

        outside = max(low - value, value - high, 0.0)
        if outside:
            scores.append(outside / (0.12 * scale))

        if len(distances) < 5:
            continue

        # Predict each measurement without using it to select its neighbors.
        count = min(len(distances), max(7, round(sqrt(len(distances)))))
        nearby = sorted(distances, key=lambda item: item[0] - item[1][index])
        neighbors = [item[2][index] for item in nearby[:count]]
        scores.append(_local_score(value, neighbors, scale))

    return float(max(scores, default=0.0))


def spot(train, test):
    """Return a suspicion score and flag for each test car, in input order."""
    references = [
        tuple(car.get(column) for column in _COLUMNS)
        for car in train
    ]
    references = [
        row for row in references if all(_number(value) for value in row)
    ]
    rows = [tuple(car.get(column) for column in _COLUMNS) for car in test]

    if not references:
        flags = [any(not _number(value) for value in row) for row in rows]
        return {"scores": [100.0 if flag else 0.0 for flag in flags], "flags": flags}

    profiles = _profiles(references)
    cutoff = 3.5
    if len(references) >= 10:
        baseline = sorted(
            _score(row, references, profiles, exclude=index)
            for index, row in enumerate(references)
        )
        cutoff = max(cutoff, _quantile(baseline, 0.975))

    scores = [_score(row, references, profiles) for row in rows]
    flags = [
        score > cutoff or any(not _number(value) for value in row)
        for score, row in zip(scores, rows)
    ]
    return {"scores": scores, "flags": flags}