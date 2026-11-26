from guess import guess


def flow(train, incoming, threshold=30):
    """Predict each arriving car's MPG and reject it if it falls below threshold."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
