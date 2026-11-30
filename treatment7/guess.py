from _t7 import t7, frame


def guess(train, test):
    g = t7("guess")
    model = g.train_model(frame(train))
    return {"mpg": [float(x) for x in g.predict_mpg(model, frame(test))]}
