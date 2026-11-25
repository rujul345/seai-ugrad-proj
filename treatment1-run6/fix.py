from math import exp, fsum, log


def fix(train, car, target, allowed_changes):
    """Find a low-cost predicted fix and the closest qualifying car."""
    result = {"changes": {}, "alternative_id": None}
    if not train:
        return result

    columns = ("Clndrs", "Volume", "Model", "origin")
    original = tuple(car[column] for column in columns)
    goals = tuple(sorted(target))
    profiles = [tuple(row[column] for column in columns) for row in train]
    spans = [max(values) - min(values) for values in zip(*profiles)]

    def meets(values):
        return all(
            value <= target[goal] if goal.endswith("-") else value >= target[goal]
            for goal, value in zip(goals, values)
        )

    def similarity_distance(profile):
        return fsum(
            abs(value - old) / span
            for value, old, span in zip(profile[:3], original[:3], spans[:3])
            if span
        ) + (profile[3] != original[3])

    observations = [
        (profile, tuple(row[goal] for goal in goals))
        for profile, row in zip(profiles, train)
    ]
    alternatives = (
        (similarity_distance(profile), row["car_id"])
        for (profile, values), row in zip(observations, train)
        if meets(values)
    )
    closest = min(alternatives, default=None)
    if closest is not None:
        result["alternative_id"] = closest[1]

    editable = [
        index for index, column in enumerate(columns)
        if column in allowed_changes
    ]
    if not editable:
        return result

    # A weighted average cannot reach a threshold outside the observed goals.
    for index, goal in enumerate(goals):
        values = (values[index] for _, values in observations)
        if goal.endswith("-"):
            if min(values) > target[goal]:
                return result
        elif max(values) < target[goal]:
            return result

    def embedding(profile):
        cylinders, volume, year, origin = profile
        return cylinders, log(volume) / 0.25, year / 3.0, origin

    exact = {}
    training = []
    for profile, values in observations:
        exact.setdefault(profile, []).append(values)
        training.append((embedding(profile), values))

    def predicts_target(profile):
        matching = exact.get(profile)
        if matching:
            return meets(fsum(values) / len(matching) for values in zip(*matching))

        cylinders, volume, year, origin = embedding(profile)
        neighbors = [
            (
                (volume - other_volume) ** 2
                + (year - other_year) ** 2
                + 0.75 * (cylinders != other_cylinders)
                + 0.5 * (origin != other_origin),
                values,
            )
            for (other_cylinders, other_volume, other_year, other_origin), values
            in training
        ]
        neighbors.sort()
        cutoff = neighbors[min(11, len(neighbors) - 1)][0]
        bandwidth = max(0.25, cutoff)
        weights = []
        nearby_goals = []
        for distance, values in neighbors:
            if distance > cutoff:
                break
            weights.append(exp(-2.0 * distance / bandwidth))
            nearby_goals.append(values)
        total_weight = fsum(weights)
        return meets(
            fsum(weight * value for weight, value in zip(weights, values))
            / total_weight
            for values in zip(*nearby_goals)
        )

    # Borrow any subset of an observed car's inputs. This lets a change
    # retain the original values wherever replacing them adds no benefit.
    candidates = set()
    for profile in exact:
        projections = [original]
        for index in editable:
            if profile[index] != original[index]:
                projections += [
                    point[:index] + (profile[index],) + point[index + 1:]
                    for point in projections
                ]
        candidates.update(projections[1:])

    def change_rank(profile):
        changed = [index for index in editable if profile[index] != original[index]]
        cost = fsum(
            allowed_changes[columns[index]]
            * abs(profile[index] - original[index])
            / (spans[index] or 1)
            for index in changed
        )
        return cost, len(changed), profile

    for profile in sorted(candidates, key=change_rank):
        if predicts_target(profile):
            result["changes"] = {
                columns[index]: profile[index]
                for index in editable
                if profile[index] != original[index]
            }
            break

    return result
