import random

from sklearn.ensemble import GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each incoming car is likely to meet the MPG threshold."""
    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    decisions = []
    if not train:
        decision = "reject" if 30.0 < threshold else "accept"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    meets_threshold = [car["Mpg+"] >= threshold for car in train]
    if all(meets_threshold) or not any(meets_threshold):
        decision = "accept" if meets_threshold[0] else "reject"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    model.fit([features(car) for car in train], meets_threshold)

    for car in incoming:
        acceptance_probability = model.predict_proba([features(car)])[0, 1]
        decisions.append("accept" if acceptance_probability >= 0.5 else "reject")

    return {"decisions": decisions}
