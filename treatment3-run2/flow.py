import random

from sklearn.ensemble import ExtraTreesClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    meets_threshold = [car["Mpg+"] >= threshold for car in train]
    if not meets_threshold:
        decision = "accept" if 30 >= threshold else "reject"
        return {"decisions": [decision for _ in incoming]}

    if all(meets_threshold) or not any(meets_threshold):
        decision = "accept" if meets_threshold[0] else "reject"
        return {"decisions": [decision for _ in incoming]}

    model = ExtraTreesClassifier(
        n_estimators=320,
        min_samples_leaf=3,
        max_features=None,
        random_state=random.randrange(2**32),
    )
    model.fit([features(car) for car in train], meets_threshold)

    decisions = []
    for car in incoming:
        accept_probability = model.predict_proba([features(car)])[0, 1]
        decisions.append("accept" if accept_probability >= 0.5 else "reject")
    return {"decisions": decisions}
