#!/usr/bin/env python3
"""Resource tables from experiments/run_log.csv: time, tokens, cost, LOC per treatment,
plus the course's `same` test (Cohen's d + Cliff's delta + KS, as in ezr.lua) on reuse pairs.

  python3 experiments/stats.py                     # all tables
  python3 experiments/stats.py --loc               # % new code per step (the histogram data)

Cost is re-priced with the same cache hit on every step (--cached tokens), because
the logged cache hit varies by server luck, not by treatment.
"""
import argparse, csv, statistics as st
from collections import defaultdict

def cohen(x, y):
    n, m = len(x), len(y)
    sd = (((n-1)*st.stdev(x)**2 + (m-1)*st.stdev(y)**2) / (n+m-2)) ** .5
    return abs(st.mean(x) - st.mean(y)) / (sd + 1e-32)

def cliffs(x, y):
    gt = sum(a > b for a in x for b in y); lt = sum(a < b for a in x for b in y)
    return abs(gt - lt) / (len(x) * len(y))

def ks(x, y):
    vals = sorted(set(x) | set(y))
    d = max(abs(sum(a <= v for a in x)/len(x) - sum(b <= v for b in y)/len(y)) for v in vals)
    return d / ((len(x) + len(y)) / (len(x) * len(y))) ** .5

def same(x, y):
    return cohen(x, y) <= .35 and cliffs(x, y) <= .195 and ks(x, y) <= 1.36

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="experiments/run_log.csv")
    ap.add_argument("--price-in", type=float, default=2)
    ap.add_argument("--price-cached", type=float, default=0.1)
    ap.add_argument("--price-out", type=float, default=10)
    ap.add_argument("--cached", type=int, default=19072)
    ap.add_argument("--loc", action="store_true")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.log)))
    runs = defaultdict(lambda: defaultdict(float))
    for r in rows:
        inp, out = int(r["input"]), int(r["output"])
        c = min(a.cached, inp)
        run = runs[(r["treatment"], int(r["run"]))]
        run["sec"] += float(r["seconds"]); run["in"] += inp; run["out"] += out
        run["tok"] += inp + out; run["loc"] += int(r["loc"])
        run["cost"] += ((inp - c)*a.price_in + c*a.price_cached + out*a.price_out) / 1e6
    ts = sorted({t for t, _ in runs})
    col = lambda t, m: [v[m] for (tt, _), v in runs.items() if tt == t]

    if a.loc:
        print("% of each run's new code written at each step (median over runs)")
        print("step  " + "  ".join(f"{t:>5}" for t in ts))
        per = defaultdict(list)
        for r in rows:
            tot = runs[(r["treatment"], int(r["run"]))]["loc"]
            per[(r["treatment"], int(r["step"]))].append(100 * int(r["loc"]) / tot)
        for s in range(1, 11):
            print(f"{s:4}  " + "  ".join(f"{st.median(per[(t, s)]):5.1f}" for t in ts))
        return

    ms = [("sec", "wall s"), ("in", "input"), ("out", "output"), ("tok", "in+out"),
          ("cost", "cost $"), ("loc", "LOC")]
    print(f"median per run (n = {len(col(ts[0], 'sec'))} runs each)")
    print("      " + "".join(f"{h:>10}" for _, h in ms))
    for t in ts:
        print(f"{t:6}" + "".join(f"{st.median(col(t, m)):10.{3 if m == 'cost' else 0}f}" for m, _ in ms))
    print("\nreuse pairs: median change, Cliff's delta, and same() verdict")
    for x, y in [("T1", "T2"), ("T3", "T4"), ("T5", "T6"), ("T1", "T6")]:
        if x not in ts or y not in ts: continue
        for m, h in ms:
            p, q = col(x, m), col(y, m)
            ch = 100 * (st.median(q) - st.median(p)) / st.median(p)
            print(f"  {x}->{y} {h:8} {ch:+6.1f}%  cliffs {cliffs(p, q):.2f}  "
                  f"{'same' if same(p, q) else 'DIFFERENT'}")

if __name__ == "__main__":
    main()