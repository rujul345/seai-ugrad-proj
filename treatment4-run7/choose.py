from guess import guess
from remember import remember


def choose(train, candidates, budget, objective, oracle):
    """Test-drive candidates and return the measured best or worst car."""
    if objective not in ("best", "worst"):
        raise ValueError("objective must be 'best' or 'worst'")
    if budget <= 0 or not candidates:
        raise ValueError("at least one candidate and one test drive are required")

    remaining = {car["car_id"]: car for car in candidates}
    known = list(train)
    inspected_ids = []
    sign = 1 if objective == "best" else -1

    for _ in range(min(budget, len(remaining))):
        pool = list(remaining.values())
        if known and len(pool) > 1:
            goals = []
            for column in ("Lbs-", "Acc+", "Mpg+"):
                low = min(car[column] for car in known)
                high = max(car[column] for car in known)
                if high > low:
                    ideal = low if column.endswith("-") else high
                    goals.append((column, ideal, high - low))

            # Use guess's feature encoding and regressor to predict the
            # squared distance that remember uses to rank measured cars.
            examples = [
                {
                    **car,
                    "Mpg+": sum(
                        ((car[column] - ideal) / span) ** 2
                        for column, ideal, span in goals
                    ),
                }
                for car in known
            ]
            predictions = guess(examples, pool)["mpg"]
            candidate, _ = min(
                zip(pool, predictions),
                key=lambda pair: (
                    sign * pair[1],
                    sign * pair[0]["car_id"],
                ),
            )
        else:
            candidate = min(pool, key=lambda car: sign * car["car_id"])

        car_id = candidate["car_id"]
        measured = {**remaining.pop(car_id), **oracle(car_id), "car_id": car_id}
        inspected_ids.append(car_id)
        known.append(measured)

    inspected = set(inspected_ids)
    ranking = remember(known, k=len(known))[f"{objective}_ids"]
    selected_id = next(car_id for car_id in ranking if car_id in inspected)
    return {"selected_id": selected_id, "inspected_ids": inspected_ids}
