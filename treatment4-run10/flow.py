from guess import guess


def flow(train, incoming, threshold=30):
    """Decide each incoming car against the MPG threshold in arrival order."""
    decisions = []
    for car in incoming:
        estimate = guess(train, [car])["mpg"][0]
        decisions.append("reject" if estimate < threshold else "accept")
    return {"decisions": decisions}
