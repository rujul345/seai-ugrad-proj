from _t7 import t7, frame


def spot(train, test):
    s = t7("spot")
    tr, cars = frame(train), frame(test)
    odd = s.unusual_cars(tr, cars)
    sus = s.suspicious_mpg(tr, cars)
    flags = (odd["unusual"] | sus["suspicious_mpg"]).tolist()
    return {"scores": [float(x) for x in odd["unusual_score"]],
            "flags": [bool(x) for x in flags]}
