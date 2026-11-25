from math import isfinite, log1p, sqrt

from guess import guess


def spot(train, test):
    """Score unusual measurements and fuel-economy claims in test order."""
    numeric = ("Clndrs", "Volume", "Model", "Lbs-", "Acc+", "Mpg+")
    discrete = ("Clndrs", "Model", "origin")

    if not test:
        return {"scores": [], "flags": []}

    def invalid(car):
        return (
            any(
                car.get(column) is None
                or not isfinite(car[column])
                or car[column] <= 0
                for column in numeric
            )
            or any(car[column] != int(car[column]) for column in discrete[:2])
            or car.get("origin") not in (1, 2, 3)
        )

    def percentile(values, fraction):
        ordered = sorted(values)
        position = fraction * (len(ordered) - 1)
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (position - lower) * (
            ordered[upper] - ordered[lower]
        )

    def profile(car):
        return (
            car["Clndrs"], log1p(car["Volume"]), car["Model"],
            car["Lbs-"], car["Acc+"],
        )

    scores = [8.0 if invalid(car) else 0.0 for car in test]
    valid_indices = [index for index, score in enumerate(scores) if score == 0.0]
    if not train or not valid_indices:
        return {"scores": scores, "flags": [score >= 1.0 for score in scores]}

    observed = {column: {car[column] for car in train} for column in discrete}
    profiles = [profile(car) for car in train]
    origins = [car["origin"] for car in train]
    floors = (2.0, 0.35, 4.0, 500.0, 2.5)
    scales = [
        max(floor, percentile(values, 0.75) - percentile(values, 0.25))
        for values, floor in zip(zip(*profiles), floors)
    ]

    def distance(left, right, same_origin):
        squared = sum(
            ((a - b) / scale) ** 2
            for a, b, scale in zip(left, right, scales)
        )
        return sqrt(squared + (0.0 if same_origin else 0.25))

    # Reuse the feature-based MPG model for weight and acceleration as well.
    goals = ("Mpg+", "Lbs-", "Acc+")
    examples = [
        train if goal == "Mpg+" else [{**car, "Mpg+": car[goal]} for car in train]
        for goal in goals
    ]
    query_cars = [test[index] for index in valid_indices]
    estimates = [guess(rows, query_cars)["mpg"] for rows in examples]

    # Calibrate on held-out training cars so fitting errors do not make the
    # flag thresholds too tight around familiar feature profiles.
    residuals = [[] for _ in goals]
    neighbor_distances = []
    if len(train) >= 8:
        for index, car in enumerate(train):
            neighbor_distances.append(min(
                distance(profiles[index], other, origins[index] == origins[j])
                for j, other in enumerate(profiles)
                if j != index
            ))
            for goal, rows, errors in zip(goals, examples, residuals):
                held_out = rows[:index] + rows[index + 1:]
                estimate = guess(held_out, [car])["mpg"][0]
                errors.append(abs(car[goal] - estimate))

    residual_limits = [
        max(floor, 1.1 * percentile(errors, 0.96)) if errors else floor
        for errors, floor in zip(residuals, (8.0, 500.0, 3.5))
    ]
    neighbor_limit = (
        max(0.85, 1.2 * percentile(neighbor_distances, 0.97))
        if neighbor_distances else 1.5
    )

    for position, index in enumerate(valid_indices):
        car = test[index]
        row = profile(car)
        measurement_score = min(
            distance(row, other, car["origin"] == origin)
            for other, origin in zip(profiles, origins)
        ) / neighbor_limit
        goal_score = max(
            abs(car[goal] - predicted[position]) / limit
            for goal, predicted, limit in zip(goals, estimates, residual_limits)
        )
        discrete_score = (
            1.5 if any(car[column] not in observed[column] for column in discrete)
            else 0.0
        )
        scores[index] = max(measurement_score, goal_score, discrete_score)

    return {"scores": scores, "flags": [score >= 1.0 for score in scores]}
