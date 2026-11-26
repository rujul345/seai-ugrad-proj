from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each incoming car meets the minimum predicted MPG."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
