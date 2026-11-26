import random

from sklearn.ensemble import GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each incoming car is likely to meet the MPG threshold."""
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

    meets_threshold = [car["Mpg+"] >= threshold for car in train]
    model = None
    if any(meets_threshold) and not all(meets_threshold):
        model = GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.04,
            max_depth=3,
            min_samples_leaf=min(5, max(1, len(train) // 10)),
            random_state=random.getrandbits(32),
        )
        model.fit([features(car) for car in train], meets_threshold)

    default_accept = meets_threshold[0] if meets_threshold else 0 >= threshold
    decisions = []
    for car in incoming:
        accept = default_accept
        if model is not None:
            accept = model.predict_proba([features(car)])[0, 1] >= 0.5
        decisions.append("accept" if accept else "reject")

    return {"decisions": decisions}
