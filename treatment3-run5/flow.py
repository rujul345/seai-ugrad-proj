from sklearn.ensemble import GradientBoostingRegressor


def flow(train, incoming, threshold=30):
    """Predict each arriving car's MPG and decide before reading the next."""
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

    model = GradientBoostingRegressor(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=5,
        random_state=0,
    )
    model.fit([features(car) for car in train], [car["Mpg+"] for car in train])

    decisions = []
    for car in incoming:
        mpg = model.predict([features(car)])[0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
