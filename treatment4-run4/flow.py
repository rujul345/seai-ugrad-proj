from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car meets the buyer's MPG minimum."""
    decisions = []
    for car in incoming:
        predicted_mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if predicted_mpg < threshold else "accept")
    return {"decisions": decisions}
