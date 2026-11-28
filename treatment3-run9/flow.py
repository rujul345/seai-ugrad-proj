import random

from sklearn.ensemble import GradientBoostingRegressor


def flow(train, incoming, threshold=30):
    """Predict each incoming car's MPG and decide before reading the next car."""
    def features(car):
        return [
            car["Clndrs"],
            car["Volume"],
            car["Model"],
            car["origin"] == 1,
            car["origin"] == 2,
            car["origin"] == 3,
        ]

    model = None
    if train:
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.04,
            max_depth=2,
            min_samples_leaf=5,
            random_state=random.getrandbits(32),
        )
        model.fit([features(car) for car in train], [car["Mpg+"] for car in train])

    decisions = []
    for car in incoming:
        mpg = 30.0 if model is None else float(model.predict([features(car)])[0])
        decisions.append("reject" if mpg < threshold else "accept")

    return {"decisions": decisions}
