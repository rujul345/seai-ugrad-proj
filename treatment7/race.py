from _t7 import t7, frame


def race(train, test, baseline):
    # T7's race has no model of its own, so race its guess model.
    g = t7("guess")
    model = g.train_model(frame(train))
    preds = g.predict_mpg(model, frame(test))
    return {"model_predictions": [float(x) for x in preds],
            "baseline_predictions": list(baseline(train, test))}
