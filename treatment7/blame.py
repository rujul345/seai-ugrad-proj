from _t7 import t7, frame


def blame(train, car, direction):
    # T7 ranks traits for the whole lot, not one car.
    table = t7("blame").blame(frame(train), "thirsty")
    return {"features": list(table["fact"])}
