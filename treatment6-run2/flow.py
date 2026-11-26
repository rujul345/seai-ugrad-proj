from guess import guess


def flow(train, incoming, threshold=30):
    """Predict each arriving car's MPG and reject it if below threshold."""
    decisions = []
    for car in incoming:
        predicted_mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if predicted_mpg < threshold else "accept")
    return {"decisions": decisions}
