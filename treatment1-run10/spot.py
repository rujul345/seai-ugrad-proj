from math import isfinite, log
from statistics import median


def spot(train, test):
    """train: cars, all columns known. test: cars with all columns present,
    some of which may hold corrupted values (typos) or suspicious Mpg
    claims. Return {"scores": [...], "flags": [...]}: one float per test
    car (higher = more suspicious) and one bool per test car (True =
    suspicious), both in the same order as test."""
    if not test:
        return {"scores": [], "flags": []}

    columns = ("Clndrs", "Volume", "Model", "origin", "Lbs-", "Acc+", "Mpg+")
    # Minimum local spreads in the original units limit the effect of ties
    # and rounding, especially in neighborhoods with quantized MPG values.
    spread_floors = (0.65, 13.0, 1.25, 0.0, 150.0, 0.9, 2.5)
    distance_scales = (2.0, 0.35, 4.0, 1.0, 0.22, 3.5, 9.0)
    log_columns = (1, 4)

    def measurements(car):
        return tuple(car.get(column) for column in columns)

    def valid(value, index):
        if value is None or not isfinite(value) or value <= 0:
            return False
        if index in (0, 2, 3):
            if value != int(value):
                return False
        if index == 3:
            return value in (1, 2, 3)
        return True

    def point(values):
        return tuple(
            (log(value) if index in log_columns else value)
            if valid(value, index) else None
            for index, value in enumerate(values)
        )

    records = []
    for car in train:
        values = measurements(car)
        records.append((car["car_id"], values, point(values)))

    ranges = {}
    for index in range(len(columns)):
        if index == 3:
            continue
        observed = [
            values[index] for _, values, features in records
            if features[index] is not None
        ]
        if observed:
            low, high = min(observed), max(observed)
            ranges[index] = (
                low, high, max(spread_floors[index], 0.08 * (high - low))
            )

    def score(car_id, values, features):
        suspicion = 0.0
        for index, value in enumerate(values):
            if features[index] is None:
                suspicion = max(suspicion, 8.0)
                continue
            if index in ranges:
                low, high, scale = ranges[index]
                excess = max(low - value, value - high, 0.0)
                if excess:
                    suspicion = max(suspicion, 2.0 + excess / scale)

        # Compare each measurement with peers selected using the other
        # measurements. A claimed MPG never influences its own peer group.
        for target in (0, 1, 4, 5, 6):
            if features[target] is None:
                continue
            predictors = [
                index for index, value in enumerate(features)
                if value is not None and index != target
            ]
            neighbors = []
            for other_id, other_values, other_features in records:
                if other_id == car_id or other_features[target] is None:
                    continue
                distance = 0.0
                for index in predictors:
                    other = other_features[index]
                    if other is None:
                        distance += 4.0
                    elif index == 3:
                        distance += 0.75 * (features[index] != other)
                    else:
                        gap = abs(features[index] - other) / distance_scales[index]
                        distance += min(gap, 6.0) ** 2
                neighbors.append((distance, other_id, other_values[target]))

            if len(neighbors) < 5:
                continue
            neighbors.sort()
            count = min(21, max(7, len(neighbors) // 8))
            peers = [value for _, _, value in neighbors[:count]]
            center = median(peers)
            spread = max(
                spread_floors[target],
                1.4826 * median(abs(value - center) for value in peers),
            )
            deviation = (values[target] - center) / spread
            if target == 6:
                # A high claim warrants more scrutiny, while a very low
                # reading can still indicate an entry error.
                deviation = max(deviation, -0.8 * deviation)
            suspicion = max(suspicion, abs(deviation))

        return float(suspicion)

    cutoff = 3.5
    if len(records) >= 40:
        # Leave-one-out scores account for genuine rare configurations in
        # the reference fleet without using the incoming batch to set flags.
        reference = sorted(score(*record) for record in records)
        cutoff = max(cutoff, min(5.0, reference[int(0.98 * (len(reference) - 1))]))

    scores = []
    for car in test:
        values = measurements(car)
        scores.append(score(car["car_id"], values, point(values)))

    return {"scores": scores, "flags": [value > cutoff for value in scores]}
