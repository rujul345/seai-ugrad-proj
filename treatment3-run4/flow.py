from random import randrange

from sklearn.ensemble import GradientBoostingClassifier


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is likely to meet the MPG threshold."""
    decisions = []
    if not train:
        for _ in incoming:
            decisions.append("reject" if 30.0 < threshold else "accept")
        return {"decisions": decisions}

    meets_threshold = [car["Mpg+"] >= threshold for car in train]
    if all(meets_threshold) or not any(meets_threshold):
        decision = "accept" if meets_threshold[0] else "reject"
        for _ in incoming:
            decisions.append(decision)
        return {"decisions": decisions}

    numeric_columns = ("Clndrs", "Volume", "Model")
    defaults = {}
    for column in numeric_columns:
        values = [car[column] for car in train if car[column] is not None]
        defaults[column] = sum(values) / len(values) if values else 0.0

    def features(car):
        numeric = [
            car[column] if car[column] is not None else defaults[column]
            for column in numeric_columns
        ]
        return numeric + [int(car["origin"] == origin) for origin in (1, 2, 3)]

    model = GradientBoostingClassifier(
        n_estimators=160,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=4,
        random_state=randrange(2**32),
    )
    model.fit([features(car) for car in train], meets_threshold)

    for car in incoming:
        probability = model.predict_proba([features(car)])[0, 1]
        decisions.append("accept" if probability >= 0.5 else "reject")

    return {"decisions": decisions}
