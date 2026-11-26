#!/usr/bin/env bash
# One official run, start to finish.   Usage (from the repo root):
#   bash scripts/one_run.sh T3 1
# Steps: fresh branch from main -> run_codex.py -> push branch + tags ->
# merge into main -> competency evaluator -> archive Codex session logs.
set -euo pipefail

T="${1:?treatment, e.g. T3}"; N="${2:?run number, e.g. 1}"
X="${T#T}"; BR="t${X}-r${N}"; DIR="treatment${X}-run${N}"
PRICES="--price-in 2 --price-cached 0.1 --price-out 10"
CODEX_HOME_DIR="${CODEX_HOME_DIR:-$HOME/codex-clean}"
ARCHIVE="$HOME/codex-official-logs"

[ -z "$(git status --porcelain --untracked-files=no -- . ':!experiments/run_log.csv' ':!experiments/results')" ] \
  || { echo "Commit or stash your changes first (git status)."; exit 1; }
git switch -q main && git pull -q origin main
git show-ref --quiet "refs/heads/$BR" && { echo "Branch $BR already exists."; exit 1; }
git switch -q -c "$BR"

echo "== Running $T run $N"
AWAKE=""; command -v caffeinate >/dev/null && AWAKE="caffeinate -i"   # keep a Mac awake
$AWAKE python3 scripts/run_codex.py --treatment "$T" --run "$N" $PRICES

echo "== Checking this run's log rows"
python3 - "$T" "$N" <<'EOF'
import csv, sys
t, n = sys.argv[1], sys.argv[2]
rows = [r for r in csv.DictReader(open("experiments/run_log.csv")) if r["treatment"] == t and r["run"] == n]
bad = [r for r in rows if r["status"] != "ok"]
tools = sum(int(r["tool_calls"]) for r in rows)
cost = sum(float(r["cost_usd"] or 0) for r in rows)
print(f"steps={len(rows)}  failed={len(bad)}  tool_calls={tools}  cost=${cost:.3f}")
for r in bad: print(f"  FAILED step {r['step']} {r['skill']}: {r['reason']}")
if tools: print("  WARNING: Codex ran commands. Check logs/stepNN_events.jsonl before counting this run.")
if any("limit" in r["reason"].lower() for r in bad):
    print("  WARNING: looks like a usage limit, not the model. Discard and redo this run later."); sys.exit(2)
EOF

git push -q origin "$BR" --tags
git switch -q main
git merge -q --no-ff -m "Merge $BR" "$BR"
git push -q origin main

echo "== Evaluating $DIR (trial $N)"
python3 experiments/run_competency.py --directory "$DIR" --trial "$N" || echo "Evaluator reported an error: note it and tell the group."

if [ -d "$CODEX_HOME_DIR/sessions" ]; then
  mkdir -p "$ARCHIVE"; mv "$CODEX_HOME_DIR/sessions" "$ARCHIVE/$BR"
  echo "== Codex session logs moved to $ARCHIVE/$BR"
fi
echo "== Done: $T run $N. Commit experiments/results/ and experiments/run_log.csv now and then."