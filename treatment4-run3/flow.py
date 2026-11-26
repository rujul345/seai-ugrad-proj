from guess import guess


def flow(train, incoming, threshold=30):
    """Decide each incoming car against the minimum MPG before reading the next."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
