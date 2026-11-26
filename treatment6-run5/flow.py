from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each incoming car meets the minimum predicted MPG."""
    decisions = []
    for car in incoming:
        predicted_mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if predicted_mpg < threshold else "accept")
    return {"decisions": decisions}
