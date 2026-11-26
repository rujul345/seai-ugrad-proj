import random

from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the minimum MPG requirement."""
    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            int(car["origin"] == 2),
            int(car["origin"] == 3),
        ]

    labels = [car["Mpg+"] >= threshold for car in train]
    if not labels:
        decision = "accept" if 30 >= threshold else "reject"
        return {"decisions": [decision for _ in incoming]}

    if all(labels) or not any(labels):
        decision = "accept" if labels[0] else "reject"
        return {"decisions": [decision for _ in incoming]}

    train_features = [features(car) for car in train]
    trees = ExtraTreesClassifier(
        n_estimators=256,
        min_samples_leaf=3,
        random_state=random.randrange(2**32),
    )
    boosting = GradientBoostingClassifier(
        n_estimators=120,
        learning_rate=0.04,
        max_depth=2,
        min_samples_leaf=5,
        random_state=random.randrange(2**32),
    )
    trees.fit(train_features, labels)
    boosting.fit(train_features, labels)

    decisions = []
    for car in incoming:
        row = [features(car)]
        tree_probability = trees.predict_proba(row)[0, 1]
        boosted_probability = boosting.predict_proba(row)[0, 1]
        probability = (tree_probability + boosted_probability) / 2
        decisions.append("accept" if probability >= 0.5 else "reject")

    return {"decisions": decisions}
