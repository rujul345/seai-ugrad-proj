import random

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge

from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Rank candidates for test drives and select using their measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if not candidates or budget <= 0:
        raise ValueError("choosing a car requires at least one available test drive")

    drive_count = min(budget, len(candidates))
    ranked = sorted(candidates, key=lambda car: car["car_id"])

    if train and drive_count < len(candidates):
        def features(car):
            return [
                car["Clndrs"],
                car["Volume"] / 100,
                (car["Model"] - 70) / 10,
                int(car["origin"] == 1),
                int(car["origin"] == 2),
                int(car["origin"] == 3),
            ]

        train_features = [features(car) for car in train]
        candidate_features = [features(car) for car in ranked]
        targets = [[car["Lbs-"], car["Acc+"]] for car in train]

        trees = ExtraTreesRegressor(
            n_estimators=256,
            min_samples_leaf=2,
            random_state=random.randrange(2**32),
        )
        linear = Ridge(alpha=0.5)
        trees.fit(train_features, targets)
        linear.fit(train_features, targets)
        predicted_other = (
            0.7 * trees.predict(candidate_features)
            + 0.3 * linear.predict(candidate_features)
        )
        predicted_mpg = guess(train, ranked)["mpg"]

        ranges = []
        for index, name in enumerate(("Lbs-", "Acc+", "Mpg+")):
            low = min(car[name] for car in train)
            high = max(car[name] for car in train)
            if high > low:
                ideal = low if name == "Lbs-" else high
                ranges.append((index, ideal, high - low))

        direction = 1 if objective == "best" else -1
        priorities = []
        for car, (weight, acceleration), mpg in zip(
            ranked, predicted_other, predicted_mpg
        ):
            predictions = (weight, acceleration, mpg)
            distance = sum(
                ((predictions[index] - ideal) / span) ** 2
                for index, ideal, span in ranges
            )
            priorities.append((direction * distance, car["car_id"], car))

        priorities.sort(key=lambda item: (item[0], item[1]))
        ranked = [car for _, _, car in priorities]

    inspected_ids = []
    measured = []
    for car in ranked[:drive_count]:
        car_id = car["car_id"]
        goals = oracle(car_id)
        inspected_ids.append(car_id)
        measured.append({
            "car_id": car_id,
            "Lbs-": goals["Lbs-"],
            "Acc+": goals["Acc+"],
            "Mpg+": goals["Mpg+"],
        })

    if len(inspected_ids) == 1:
        return {"selected_id": inspected_ids[0], "inspected_ids": inspected_ids}

    reference = train + measured
    ordering = remember(reference, k=len(reference))[objective + "_ids"]
    inspected = set(inspected_ids)
    selected_id = next(car_id for car_id in ordering if car_id in inspected)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
