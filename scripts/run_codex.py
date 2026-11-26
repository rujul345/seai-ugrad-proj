#!/usr/bin/env python3
"""Run one official treatment run (T1-T6, 10 steps) through the Codex CLI (`codex exec`),
on your ChatGPT plan. Each step is a fresh, non-interactive Codex session in a
brand-new empty folder, so Codex never sees your repo, data or other runs.

Setup (once):
  npm install -g @openai/codex                  # needs Node.js
  mkdir -p ~/codex-clean
  CODEX_HOME=~/codex-clean codex login          # choose "Sign in with ChatGPT"
Runs use ~/codex-clean as Codex's home, so no old chat history is on disk for
Codex to find. Its session logs from official runs collect there.

Use (from your repo root, on the run's branch, e.g. `git switch -c t1-r2`):
  python3 run_codex.py --treatment T1 --run 2 --price-in 2 --price-cached 0.1 --price-out 10
  python3 run_codex.py --treatment T1 --run 2 --dry-run     # test without Codex

T5/T6 also need timm/ezr's ezr.py saved at lib/ezr.py (pasted into every
prompt and copied into the run folder before step 1, tagged step0).

It writes treatment1-run2/<skill>.py, logs/ with every prompt and reply, appends
one line per step to experiments/run_log.csv, and commits + tags each step
(t1-r2-step1 ... t1-r2-step10). Push afterwards: git push origin t1-r2 --tags
"""
import argparse, csv, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

PASTE = re.compile(r"\[PASTE THE FULL CONTENTS OF (\w+\.py) HERE\]")

def load_prompts(md):
    text = Path(md).read_text()
    pat = re.compile(r"### (T\d) prompt (\d+): (\w+)\n\n```text\n(.*?)```", re.S)
    found = {(t, int(i)): (skill, body) for t, i, skill, body in pat.findall(text)}
    if not found:
        sys.exit(f"No prompts found in {md}")
    return found

def fill(body, folder):
    """Replace each [PASTE ...] placeholder with this run's own earlier file."""
    def sub(m):
        f = folder / m.group(1)
        return f.read_text() if f.exists() else "# (file missing: earlier step failed)\n"
    return PASTE.sub(sub, body)

def extract_code(reply):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", reply, re.S)
    return max(blocks, key=len) if blocks else None

def loc(code):
    return sum(1 for l in code.splitlines() if l.strip() and not l.strip().startswith("#"))

def fake_codex(prompt, skill):
    """--dry-run stand-in for Codex: same outputs, no model call."""
    reply = f"```python\ndef {skill}(*args):\n    return {{}}\n```"
    events = [{"type": "turn.completed", "usage": {"input_tokens": 100,
               "cached_input_tokens": 0, "output_tokens": 20, "reasoning_output_tokens": 0}}]
    return 0, reply, events, ""

def run_codex(prompt, args):
    """One fresh `codex exec` session in a new empty folder; prompt sent on stdin."""
    work = Path(tempfile.mkdtemp(prefix="codex-step-"))
    last = work.parent / (work.name + "-last.txt")
    cmd = [args.codex, "exec", "--json", "--skip-git-repo-check",
           "--sandbox", "read-only", "-o", str(last)]
    if args.model:
        cmd += ["-m", args.model]
    for c in args.config:
        cmd += ["-c", c]
    cmd.append("-")  # read the prompt from stdin
    try:
        env = dict(os.environ)
        if args.codex_home:
            env["CODEX_HOME"] = args.codex_home  # clean home: no old chat history on disk
        p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                           cwd=work, timeout=args.timeout, env=env)
        events = []
        for line in p.stdout.splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
        reply = last.read_text() if last.exists() else ""
        return p.returncode, reply, events, p.stderr[-2000:]
    except subprocess.TimeoutExpired:
        return -1, "", [], f"timeout after {args.timeout}s"
    finally:
        shutil.rmtree(work, ignore_errors=True)
        last.unlink(missing_ok=True)

def git(*a):
    subprocess.run(["git", *a], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--treatment", required=True, choices=["T1", "T2", "T3", "T4", "T5", "T6"])
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--prompts", default="prompts/treatment_prompts.md")
    ap.add_argument("--codex", default="codex", help="path to the codex command")
    ap.add_argument("--model", default="gpt-6.2-sol")
    ap.add_argument("--config", action="append", default=[],
                    help='extra codex -c overrides, e.g. model_reasoning_effort="low"')
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--codex-home", default=str(Path.home() / "codex-clean"),
                    help="separate CODEX_HOME with no chat history (log in there once); '' to use ~/.codex")
    ap.add_argument("--price-in", type=float)
    ap.add_argument("--price-cached", type=float)
    ap.add_argument("--price-out", type=float)
    ap.add_argument("--ezr", default="lib/ezr.py", help="ezr.py to paste into T5/T6 prompts")
    ap.add_argument("--log", default="experiments/run_log.csv")
    ap.add_argument("--no-git", action="store_true", help="skip commit + tag")
    ap.add_argument("--dry-run", action="store_true", help="fake Codex, to test the pipeline")
    a = ap.parse_args()

    prompts = load_prompts(a.prompts)
    if not a.dry_run:
        found = shutil.which(a.codex)
        if not found:
            sys.exit(f"Can't find '{a.codex}'. Install the Codex CLI (npm install -g @openai/codex) or pass --codex /full/path")
        a.codex = str(Path(found).resolve())
        if a.codex_home:
            h = Path(a.codex_home).expanduser()
            h.mkdir(parents=True, exist_ok=True)
            st = subprocess.run([a.codex, "login", "status"], capture_output=True, text=True,
                                env={**os.environ, "CODEX_HOME": str(h)})
            msg = (st.stdout + st.stderr).strip()
            if st.returncode != 0 or "not logged in" in msg.lower():
                sys.exit(f"Codex is not logged in for {h} ({msg or 'no message'}).\n"
                         f"Run once:  CODEX_HOME={h} codex login   (finish the browser sign-in)")
            print(f"Login check: {msg}")
            old = [f for f in h.rglob("*.jsonl")]
            print(f"Using clean Codex home {h} ({len(old)} earlier session logs there)")
            a.codex_home = str(h)
    tnum = a.treatment[1:]
    folder = Path(f"treatment{tnum}-run{a.run}")
    if folder.exists() and any(f.name != "ezr.py" for f in folder.glob("*.py")):
        sys.exit(f"{folder} already has files: pick a new run number")
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    tag_base = f"t{tnum}-r{a.run}"
    if not a.no_git:
        branch = subprocess.run(["git", "branch", "--show-current"],
                                capture_output=True, text=True).stdout.strip()
        if branch != tag_base:
            sys.exit(f"You are on branch '{branch}'. Run: git switch main && git switch -c {tag_base}")

    if a.treatment in ("T5", "T6"):
        lib = Path(a.ezr)
        if not lib.exists():
            sys.exit(f"T5/T6 need {lib}: save timm/ezr's ezr.py there (or pass --ezr)")
        shutil.copy(lib, folder / "ezr.py")      # background library, not new code
        if not a.no_git:
            git("add", str(folder))
            git("commit", "-q", "--allow-empty", "-m", f"{tag_base} step0 background ezr.py")
            git("tag", f"{tag_base}-step0")
        print(f"Copied {lib} into {folder}/ (tag {tag_base}-step0, not counted as new code)")

    log = Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log.exists()
    steps = sorted(i for (t, i) in prompts if t == a.treatment)

    for i in steps:
        skill, body = prompts[(a.treatment, i)]
        prompt = fill(body, folder)
        (folder / "logs" / f"step{i:02d}_prompt.txt").write_text(prompt)
        print(f"{tag_base} step {i} {skill} ...", flush=True)

        t0 = time.time()
        code_rc, reply, events, err = (fake_codex(prompt, skill) if a.dry_run
                                       else run_codex(prompt, a))
        secs = round(time.time() - t0, 1)
        (folder / "logs" / f"step{i:02d}_reply.txt").write_text(reply)
        (folder / "logs" / f"step{i:02d}_events.jsonl").write_text(
            "\n".join(json.dumps(e) for e in events))

        u = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "reasoning_output_tokens": 0}
        for e in events:
            if e.get("type") == "turn.completed":
                for k in u:
                    u[k] += e.get("usage", {}).get(k, 0) or 0
        tools = sum(1 for e in events if str(e.get("type", "")).startswith("item.")
                    and (e.get("item") or {}).get("type") in ("command_execution", "file_change", "mcp_tool_call"))

        status, reason = "ok", ""
        code = extract_code(reply)
        if code_rc != 0:
            status, reason = "failed", f"codex exit {code_rc}: {err.strip()[:200]}"
        if code is None:
            status, reason = "failed", reason or "no python block in reply"
            code = ""
        (folder / f"{skill}.py").write_text(code)

        cost = ""
        if None not in (a.price_in, a.price_cached, a.price_out):
            unc = u["input_tokens"] - u["cached_input_tokens"]
            cost = round((unc * a.price_in + u["cached_input_tokens"] * a.price_cached
                          + u["output_tokens"] * a.price_out) / 1e6, 6)

        row = dict(treatment=a.treatment, run=a.run, step=i, skill=skill, status=status,
                   reason=reason, loc=loc(code), input=u["input_tokens"],
                   cached_input=u["cached_input_tokens"], output=u["output_tokens"],
                   reasoning=u["reasoning_output_tokens"], tool_calls=tools,
                   seconds=secs, cost_usd=cost)
        with open(log, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new_log:
                w.writeheader(); new_log = False
            w.writerow(row)

        if not a.no_git:
            git("add", str(folder))
            git("commit", "-q", "--allow-empty", "-m", f"{tag_base} step{i} {skill}")
            git("tag", f"{tag_base}-step{i}")
        print(f"    {status}{(': ' + reason) if reason else ''} | {row['loc']} LOC | "
              f"{secs}s | in/cached/out {u['input_tokens']}/{u['cached_input_tokens']}/"
              f"{u['output_tokens']} | tools {tools} | ${cost}")

    print(f"\nDone. Next: git push origin {tag_base} --tags")
    print(f"Then:  python3 experiments/run_competency.py --directory {folder} --trial {a.run}")

if __name__ == "__main__":
    main()