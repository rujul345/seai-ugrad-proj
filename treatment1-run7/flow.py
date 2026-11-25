from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the buyer's MPG threshold."""
    decisions = []
    for car in incoming:
        mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if mpg < threshold else "accept")
    return {"decisions": decisions}
