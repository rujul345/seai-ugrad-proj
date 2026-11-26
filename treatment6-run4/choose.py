import ezr
from guess import guess


def choose(train, candidates, budget, objective, oracle):
    """Use test drives to find a car at either end of the overall goal ranking."""
    if budget < 1 or not candidates:
        raise ValueError("Choosing a car requires a candidate and a test drive.")
    if objective not in ("best", "worst"):
        raise ValueError("Objective must be 'best' or 'worst'.")

    goals = ["Lbs-", "Acc+", "Mpg+"]
    reference = ezr.Tbl([goals, *([car[name] for name in goals] for car in train)])
    pick = min if objective == "best" else max

    def score(car):
        return ezr.ydist(reference, [car[name] for name in goals])

    # Guess uses only the input features and expects its target under "Mpg+".
    # Squared distance lets the neighbors estimate the overall goal loss.
    def example(car):
        return {**car, "Mpg+": score(car) ** 2}

    examples = [example(car) for car in train]
    remaining = list(candidates)
    inspected = []

    for _ in range(min(budget, len(remaining))):
        if examples:
            estimates = guess(examples, remaining)["mpg"]
            index = pick(range(len(remaining)), key=estimates.__getitem__)
        else:
            index = 0

        car = remaining.pop(index)
        car_id = car["car_id"]
        measured = {**car, **oracle(car_id)}
        inspected.append((car_id, measured))
        if not train:
            ezr.addRow(reference, [measured[name] for name in goals])
            examples = [example(row) for _, row in inspected]
        else:
            examples.append(example(measured))

    selected_id, _ = pick(inspected, key=lambda item: score(item[1]))
    return {
        "selected_id": selected_id,
        "inspected_ids": [car_id for car_id, _ in inspected],
    }
