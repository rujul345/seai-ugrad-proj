import pandas as pd
from _t7 import t7, frame


def fix(train, car, target, allowed_changes):
    # T7's fix_changes edits goal columns, which the contract doesn't allow.
    rules = {col: ("<=" if col.endswith("-") else ">=", limit)
             for col, limit in target.items()}
    lot = frame(train)
    alt = t7("fix").find_alternative(pd.Series(car), lot, lot, rules)
    return {"changes": {},
            "alternative_id": None if alt is None else int(alt["car_id"])}
