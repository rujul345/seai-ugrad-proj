#!/usr/bin/env python3
"""One-command demos for every skill, on any treatment run folder.

  python3 demo.py --dir treatment6-run1 --skill choose   # one demo
  python3 demo.py --dir treatment6-run1 --all            # all ten, in step order
  python3 demo.py --list                                 # the ten customer asks

Each demo loads data/auto93.csv, shuffles it with --seed, splits it 50/50
into train/test, calls the skill in the run folder with the contract from
docs/evaluation.md, and prints the answer plus a quick sanity check. The
skill files are imported from --dir, so the same command works for T1-T7.
"""
import argparse, csv, importlib, random, statistics, sys, time
from pathlib import Path

GOALS = ["Lbs-", "Acc+", "Mpg+"]
SKILLS = ["remember", "guess", "certify", "flow", "blame",
          "justify", "choose", "fix", "spot", "race"]
ASKS = {
  "remember": "Which of my cars are the best and worst on the lot?",
  "guess":    "What mpg will this car get before I test-drive it?",
  "certify":  "Are American cars really thirstier than Japanese ones, or is that noise?",
  "flow":     "Cars arrive one at a time: keep or reject each before the next one comes?",
  "blame":    "Why does this car get such poor mpg?",
  "justify":  "Should I recommend this car, and why should the buyer believe me?",
  "choose":   "Find me a great car, but I only have 10 test drives.",
  "fix":      "What would it take for this car to hit 30 mpg?",
  "spot":     "Which listings look like typos or fake mpg claims?",
  "race":     "Is your mpg predictor actually better than the simple one?",
}

# ---------- data ----------------------------------------------------------
def num(s):
    if s.strip() == "?": return None
    try: return int(s)
    except ValueError: return float(s)

def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    return [dict(zip(head, map(num, r)), car_id=i) for i, r in enumerate(rows[1:])]

def features(car):
    return {k: v for k, v in car.items() if k not in GOALS}

def split(cars, seed):
    cars = cars[:]
    random.Random(seed).shuffle(cars)
    n = len(cars) // 2
    return cars[:n], cars[n:]

def d2h(car, train):
    """Distance to heaven (0 = best), min-max normalized over train."""
    out = 0
    for g in GOALS:
        vals = [c[g] for c in train if c[g] is not None]
        lo, hi = min(vals), max(vals)
        x = (car[g] - lo) / (hi - lo + 1e-32)
        out += (x - (0 if g.endswith("-") else 1)) ** 2
    return (out / len(GOALS)) ** 0.5

def mae(pred, true):
    return statistics.mean(abs(p - t) for p, t in zip(pred, true))

# ---------- one demo per skill -------------------------------------------
def demo_remember(f, train, test):
    out = f(train, k=5)
    by = {c["car_id"]: c for c in train}
    for name in ["best_ids", "worst_ids"]:
        print(f"  {name}:")
        for i in out[name]:
            c = by[i]
            print(f"    car {i:3}: {c['Lbs-']} lbs, acc {c['Acc+']}, {c['Mpg+']} mpg")
    best = statistics.mean(d2h(by[i], train) for i in out["best_ids"])
    worst = statistics.mean(d2h(by[i], train) for i in out["worst_ids"])
    print(f"  check: mean distance-to-heaven best={best:.2f} worst={worst:.2f} (best should be lower)")

def demo_guess(f, train, test):
    out = f(train, [features(c) for c in test])
    true = [c["Mpg+"] for c in test]
    mean = statistics.mean(c["Mpg+"] for c in train)
    for c, p in list(zip(test, out["mpg"]))[:5]:
        print(f"  car {c['car_id']:3}: guessed {p:5.1f} mpg, actual {c['Mpg+']}")
    print(f"  check: MAE {mae(out['mpg'], true):.2f} vs always-guess-the-mean {mae([mean]*len(true), true):.2f}")

def demo_certify(f, train, test):
    us = [c["Mpg+"] for c in train + test if c["origin"] == 1]
    jp = [c["Mpg+"] for c in train + test if c["origin"] == 3]
    out = f(us, jp)
    print(f"  US cars (n={len(us)}) mean {statistics.mean(us):.1f} mpg; "
          f"Japanese (n={len(jp)}) mean {statistics.mean(jp):.1f} mpg")
    print(f"  different={out['different']}, effect={out['effect']:.2f}")
    same = f(us[: len(us)//2], us[len(us)//2 :])
    print(f"  check (US vs US): different={same['different']}, effect={same['effect']:.2f} (should be False)")

def demo_flow(f, train, test, threshold=30):
    out = f(train, (features(c) for c in test), threshold=threshold)
    d = out["decisions"]
    right = sum((x == "reject") == (c["Mpg+"] < threshold) for x, c in zip(d, test))
    print(f"  {d.count('accept')} accepted, {d.count('reject')} rejected of {len(d)} arrivals")
    print(f"  check: {right}/{len(d)} decisions agree with the real mpg ({100*right/len(d):.0f}%)")

def demo_blame(f, train, test):
    car = min(test, key=lambda c: c["Mpg+"])
    out = f(train, car, "poor")
    print(f"  car {car['car_id']}: {car['Mpg+']} mpg, {car['Clndrs']} cylinders, "
          f"volume {car['Volume']}, model year {car['Model']}")
    print(f"  blamed: {out['features']}")
    bad = [x for x in out["features"] if x in GOALS or x == "HpX"]
    print(f"  check: names no goal column or HpX -> {'ok' if not bad else 'FAIL ' + str(bad)}")

def demo_justify(f, train, test):
    car = max(test, key=lambda c: c["Mpg+"])
    out = f(train, car, "accept")
    print(f"  car {car['car_id']}: {car['Mpg+']} mpg, {car['Lbs-']} lbs")
    print(f"  verdict: {out['verdict']}; features: {out['features']}")
    print(f"  reason: {out['reason']}")

def demo_choose(f, train, test, budget=10):
    by, used = {c["car_id"]: c for c in test}, []
    def oracle(i):
        if len(used) >= budget: raise RuntimeError("budget spent")
        used.append(i)
        return {g: by[i][g] for g in GOALS}
    out = f(train, [features(c) for c in test], budget, "best", oracle)
    pick = by[out["selected_id"]]
    ranks = sorted(test, key=lambda c: d2h(c, train))
    rank = ranks.index(pick) + 1
    print(f"  picked car {pick['car_id']}: {pick['Lbs-']} lbs, acc {pick['Acc+']}, {pick['Mpg+']} mpg")
    print(f"  check: {len(used)} test drives used (budget {budget}); "
          f"pick ranks {rank} of {len(test)} (top {100*rank/len(test):.0f}%)")

def demo_fix(f, train, test):
    target = {"Mpg+": 30}
    car = next(c for c in test if c["Mpg+"] < 25)
    allowed = {"Clndrs": 1.0, "Volume": 1.0, "Model": 1.0, "origin": 1.0}
    out = f(train, car, target, allowed)
    print(f"  car {car['car_id']}: {car['Mpg+']} mpg; target {target}")
    print(f"  changes: {out['changes']}")
    alt = next((c for c in train if c["car_id"] == out["alternative_id"]), None)
    print(f"  alternative: car {out['alternative_id']}" +
          (f" ({alt['Mpg+']} mpg)" if alt else ""))
    bad = [k for k in out["changes"] if k not in allowed]
    print(f"  check: only allowed columns changed -> {'ok' if not bad else 'FAIL ' + str(bad)}")

def demo_spot(f, train, test, n_bad=10, seed=1):
    test = [dict(c) for c in test]
    bad = random.Random(seed).sample(range(len(test)), n_bad)
    for j, i in enumerate(bad):
        test[i]["Lbs-" if j % 2 else "Mpg+"] *= 10      # a typo: one extra zero
    out = f(train, test)
    top = sorted(range(len(test)), key=lambda i: -out["scores"][i])[:n_bad]
    hits = len(set(top) & set(bad))
    print(f"  planted {n_bad} typos (an extra zero on Lbs- or Mpg+); {sum(out['flags'])} cars flagged")
    print(f"  check: {hits}/{n_bad} planted typos are in the {n_bad} highest scores")

def demo_race(f, train, test):
    def baseline(tr, te):
        m = statistics.mean(c["Mpg+"] for c in tr)
        return [m for _ in te]
    out = f(train, [features(c) for c in test], baseline)
    true = [c["Mpg+"] for c in test]
    print(f"  model MAE {mae(out['model_predictions'], true):.2f}; "
          f"baseline MAE {mae(out['baseline_predictions'], true):.2f} (lower is better)")

DEMOS = {s: globals()[f"demo_{s}"] for s in SKILLS}

# ---------- main ----------------------------------------------------------
def run(folder, skill, train, test):
    print(f"\n== {skill}: \"{ASKS[skill]}\"")
    try:
        f = getattr(importlib.import_module(skill), skill)
    except Exception as e:
        print(f"  could not import {folder}/{skill}.py: {e}")
        return False
    t0 = time.time()
    try:
        DEMOS[skill](f, train, test)
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}")
        return False
    print(f"  ({time.time()-t0:.2f}s)")
    return True

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", help="treatment run folder, e.g. treatment6-run1")
    ap.add_argument("--skill", choices=SKILLS)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--data", default="data/auto93.csv")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.list:
        for s in SKILLS: print(f"{s:9} {ASKS[s]}")
        return
    if not a.dir or not (a.skill or a.all):
        ap.error("give --dir and either --skill NAME or --all")
    folder = Path(a.dir).resolve()
    if not folder.is_dir(): sys.exit(f"no such folder: {folder}")
    sys.path.insert(0, str(folder))            # skills import each other (and ezr.py) from here
    train, test = split(load(a.data), a.seed)
    print(f"{folder.name}: {len(train)} train / {len(test)} test cars, seed {a.seed}")
    ok = [run(folder, s, train, test) for s in (SKILLS if a.all else [a.skill])]
    if a.all: print(f"\n{sum(ok)}/{len(ok)} demos ran")
    sys.exit(0 if all(ok) else 1)

if __name__ == "__main__":
    main()