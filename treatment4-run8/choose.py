from statistics import median

from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive promising candidates and select by their measured goals."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget < 1 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    goals = (("Lbs-", False), ("Acc+", True), ("Mpg+", True))
    direction = 1 if objective == "best" else -1
    candidates = sorted(candidates, key=lambda car: car["car_id"])
    scales = []
    predicted_goals = {}

    if train and len(candidates) > budget:
        defaults = {
            name: median(car[name] for car in train)
            for name in ("Clndrs", "Volume", "Model")
        }
        features = [
            {
                **car,
                **{name: value for name, value in defaults.items()
                   if car[name] is None},
            }
            for car in candidates
        ]

    for name, maximize in goals:
        if not train:
            break
        low = min(car[name] for car in train)
        high = max(car[name] for car in train)
        if high == low:
            continue
        scales.append((name, high if maximize else low, high - low))
        if len(candidates) > budget:
            target_rows = (
                train if name == "Mpg+"
                else [{**car, "Mpg+": car[name]} for car in train]
            )
            predicted_goals[name] = guess(target_rows, features)["mpg"]

    def score(values):
        return sum(
            ((values[name] - ideal) / span) ** 2
            for name, ideal, span in scales
        )

    if predicted_goals:
        order = sorted(
            range(len(candidates)),
            key=lambda index: (
                direction * score({
                    name: predictions[index]
                    for name, predictions in predicted_goals.items()
                }),
                candidates[index]["car_id"],
            ),
        )
        candidates = [candidates[index] for index in order]

    measured = []
    for car in candidates[:budget]:
        car_id = int(car["car_id"])
        measured.append({**oracle(car_id), "car_id": car_id})

    if scales:
        selected_id = min(
            measured,
            key=lambda car: (direction * score(car), car["car_id"]),
        )["car_id"]
    else:
        selected_id = remember(measured, k=1)[objective + "_ids"][0]

    return {
        "selected_id": selected_id,
        "inspected_ids": [car["car_id"] for car in measured],
    }
