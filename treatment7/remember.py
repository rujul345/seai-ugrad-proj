from _t7 import t7, frame


def remember(train, k=10):
    scored = t7("core").score_cars(frame(train))
    ranked = scored.sort_values("score", ascending=False)
    return {
        "best_ids": [int(i) for i in ranked["car_id"].head(k)],
        "worst_ids": [int(i) for i in ranked["car_id"].tail(k)[::-1]],
    }
