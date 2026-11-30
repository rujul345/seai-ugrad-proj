import pandas as pd
from _t7 import t7, frame


def justify(train, car, verdict):
    j, f = t7("justify"), t7("flow")
    lot = pd.concat([frame(train), frame([car])], ignore_index=True)
    label, _ = j.verdict(lot, len(lot) - 1)
    row = lot.iloc[-1]
    lines = j.why(lot, row) + j.wrong_for_buyer(row)
    return {
        "verdict": "accept" if label == "good buy" else "reject",
        "features": f.failed_requirements(row),
        "reason": "; ".join(lines) or label,
    }
