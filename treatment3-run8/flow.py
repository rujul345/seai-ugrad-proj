from random import randrange

from sklearn.ensemble import GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the buyer's minimum MPG."""
    def features(car):
        origin = car["origin"]
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(origin == 1),
            int(origin == 2),
            int(origin == 3),
        ]

    meets_minimum = [car["Mpg+"] >= threshold for car in train]
    if not meets_minimum or all(meets_minimum) or not any(meets_minimum):
        accept = meets_minimum[0] if meets_minimum else 0.0 >= threshold
        decision = "accept" if accept else "reject"
        return {"decisions": [decision for car in incoming]}

    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=randrange(2**32),
    )
    model.fit([features(car) for car in train], meets_minimum)

    decisions = []
    for car in incoming:
        accept = model.predict_proba([features(car)])[0][1] >= 0.5
        decisions.append("accept" if accept else "reject")
    return {"decisions": decisions}
