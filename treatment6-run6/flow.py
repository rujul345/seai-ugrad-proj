from guess import guess


def flow(train, incoming, threshold=30):
    """Decide whether each arriving car is predicted to meet the MPG threshold."""
    decisions = []
    for car in incoming:
        predicted_mpg = guess(train, [car])["mpg"][0]
        decisions.append("reject" if predicted_mpg < threshold else "accept")
    return {"decisions": decisions}
