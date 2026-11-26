from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the minimum predicted MPG."""
    decisions = []
    predicted_by_features = {}

    for car in incoming:
        features = (car["Clndrs"], car["Volume"], car["Model"], car["origin"])
        if features not in predicted_by_features:
            predicted_by_features[features] = guess(train, [car])["mpg"][0]

        mpg = predicted_by_features[features]
        decisions.append("reject" if mpg < threshold else "accept")

    return {"decisions": decisions}
