import importlib
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
NAMES = ["core", "guess", "certify", "flow", "blame", "justify",
         "choose", "fix", "spot", "race", "remember"]

_loaded = {}


def t7(name):
    # T7's files share names with these adapters, so import them from src/
    # and then put sys.modules back the way it was.
    if name in _loaded:
        return _loaded[name]

    saved = {n: sys.modules.pop(n) for n in NAMES if n in sys.modules}
    sys.path.insert(0, str(SRC))
    try:
        module = importlib.import_module(name)
        for n in NAMES:
            if n in sys.modules:
                _loaded.setdefault(n, sys.modules[n])
    finally:
        sys.path.remove(str(SRC))
        for n in NAMES:
            sys.modules.pop(n, None)
        sys.modules.update(saved)

    return module


def frame(records):
    return pd.DataFrame(list(records))
