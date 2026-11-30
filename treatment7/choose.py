from _t7 import t7, frame


def choose(train, candidates, budget, objective, oracle):
    c, f = t7("choose"), t7("flow")
    # Test-drive the first `budget` cars in T7's arrival order.
    order = f.arrival_order(frame(candidates), seed=1).head(budget)
    rows = []
    for _, car in order.iterrows():
        seen = dict(car)
        seen.update(oracle(int(car["car_id"])))
        rows.append(seen)
    best, worst, _ = c.choose(frame(rows), budget=len(rows), seed=1,
                              reference=frame(train))
    pick = best if objective == "best" else worst
    return {"selected_id": int(pick["car_id"]),
            "inspected_ids": [int(r["car_id"]) for r in rows]}
