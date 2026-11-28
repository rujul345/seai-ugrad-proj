import random

from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier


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

    below_threshold = [car["Mpg+"] < threshold for car in train]
    if not any(below_threshold):
        return {"decisions": ["accept" for car in incoming]}
    if all(below_threshold):
        return {"decisions": ["reject" for car in incoming]}

    train_features = [features(car) for car in train]
    boosted = GradientBoostingClassifier(
        n_estimators=160,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=4,
        random_state=random.randrange(2**32),
    )
    trees = ExtraTreesClassifier(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    boosted.fit(train_features, below_threshold)
    trees.fit(train_features, below_threshold)

    decisions = []
    for car in incoming:
        row = [features(car)]
        probability_below = (
            boosted.predict_proba(row)[0, 1] + trees.predict_proba(row)[0, 1]
        ) / 2
        decisions.append("reject" if probability_below > 0.5 else "accept")

    return {"decisions": decisions}
