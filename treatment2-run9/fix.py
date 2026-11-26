from itertools import product
from math import isclose

from guess import guess


def fix(train, car, target, allowed_changes):
    """Find low-cost feature changes and a nearby car that meets the target."""
    if not train:
        return {"changes": {}, "alternative_id": None}

    features = ("Clndrs", "Volume", "Model", "origin")
    observed = {
        name: sorted({known[name] for known in train})
        for name in features
    }
    spans = {
        name: values[-1] - values[0]
        for name, values in observed.items()
    }
    original = tuple(car[name] for name in features)

    def meets_target(known):
        return all(
            known[name] <= threshold if name.endswith("-")
            else known[name] >= threshold
            for name, threshold in target.items()
        )

    def distance(name, old, new):
        span = spans[name]
        return abs(new - old) / span if span else float(old != new)

    def alternative_key(known):
        cost = sum(
            allowed_changes.get(name, 1.0) * distance(name, car[name], known[name])
            for name in features
        )
        return cost, known["car_id"]

    # Keep joint outcomes for cars with identical inputs.
    outcomes = {}
    alternatives = []
    for known in train:
        values = tuple(known[name] for name in features)
        qualifies = meets_target(known)
        outcomes.setdefault(values, []).append(qualifies)
        if qualifies:
            alternatives.append(known)

    alternative = min(alternatives, key=alternative_key, default=None)
    result = {
        "changes": {},
        "alternative_id": alternative["car_id"] if alternative is not None else None,
    }

    options = []
    for name, old in zip(features, original):
        choices = [(old, 0.0)]
        if name in allowed_changes:
            choices.extend(
                (new, allowed_changes[name] * distance(name, old, new))
                for new in observed[name]
                if new != old
            )
        options.append(choices)

    candidates = []
    for combination in product(*options):
        values = tuple(value for value, _ in combination)
        if values != original:
            cost = sum(cost for _, cost in combination)
            count = sum(new != old for new, old in zip(values, original))
            candidates.append((cost, count, values))
    if not candidates:
        return result
    candidates.sort()

    # Neighbor estimates are weighted averages and cannot exceed observed bounds.
    references = {}
    for name, threshold in target.items():
        values = [known[name] for known in train]
        if name.endswith("-"):
            if min(values) > threshold:
                return result
        elif max(values) < threshold:
            return result
        references[name] = (
            train if name == "Mpg+"
            else [dict(known, **{"Mpg+": known[name]}) for known in train]
        )

    batch_size = 64
    for start in range(0, len(candidates), batch_size):
        batch = [values for _, _, values in candidates[start:start + batch_size]]
        supported = {
            values for values in batch
            if values in outcomes and sum(outcomes[values]) * 2 > len(outcomes[values])
        }
        unseen = []
        for values in batch:
            if values in supported:
                break
            if values not in outcomes:
                unseen.append(values)

        # Reuse the MPG estimator for each requested goal on unseen inputs.
        for name, threshold in target.items():
            if not unseen:
                break
            inputs = [dict(zip(features, values)) for values in unseen]
            estimates = guess(references[name], inputs)["mpg"]
            minimize = name.endswith("-")
            unseen = [
                values for values, estimate in zip(unseen, estimates)
                if (estimate <= threshold if minimize else estimate >= threshold)
                or isclose(estimate, threshold, rel_tol=1e-12, abs_tol=1e-12)
            ]

        supported.update(unseen)
        for values in batch:
            if values in supported:
                result["changes"] = {
                    name: new for name, old, new in zip(features, original, values)
                    if new != old
                }
                return result

    return result
