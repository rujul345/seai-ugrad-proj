import random

from sklearn.ensemble import GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""

    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 1),
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    meets_threshold = [car["Mpg+"] >= threshold for car in train]
    decisions = []

    if not meets_threshold or all(meets_threshold) or not any(meets_threshold):
        meets_minimum = meets_threshold[0] if meets_threshold else 0 >= threshold
        decision = "accept" if meets_minimum else "reject"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    model = GradientBoostingClassifier(
        n_estimators=160,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.getrandbits(32),
    )
    model.fit([features(car) for car in train], meets_threshold)

    for car in incoming:
        accept_probability = model.predict_proba([features(car)])[0, 1]
        decisions.append("accept" if accept_probability >= 0.5 else "reject")

    return {"decisions": decisions}
