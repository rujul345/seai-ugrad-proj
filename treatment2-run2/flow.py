from guess import guess


def flow(train, incoming, threshold=30):
    """Classify each car against the MPG threshold as it arrives."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
