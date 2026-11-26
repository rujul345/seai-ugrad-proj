from guess import guess


def flow(train, incoming, threshold=30):
    """Return one MPG threshold decision per car, in arrival order."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
