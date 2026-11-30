from _t7 import t7, frame


def flow(train, incoming, threshold=30):
    # Incoming cars have no MPG, so use T7's guess for it.
    g, f = t7("guess"), t7("flow")
    model = g.train_model(frame(train))
    cars = frame(incoming)
    cars["Mpg+"] = g.predict_mpg(model, cars)
    rule = {"Mpg+": (">=", threshold)}

    decisions = []
    for _, car in cars.iterrows():
        failed = f.failed_requirements(car, rule)
        decisions.append("reject" if failed else "accept")
    return {"decisions": decisions}
