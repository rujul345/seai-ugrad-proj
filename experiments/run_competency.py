
import argparse
import importlib
import json
import subprocess
import sys
import traceback
import numpy as np
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"

SKILLS = [
    "remember", "guess", "certify", "flow", "blame",
    "justify", "choose", "fix", "spot", "race"
]


def check_decisions(values, count):
    if len(values) != count:
        raise ValueError("Incorrect number of decisions")

    decisions = []

    for value in values:
        if isinstance(value, (bool, np.bool_)):
            decisions.append(bool(value))

        elif isinstance(value, (int, np.integer)) and value in (0, 1):
            decisions.append(bool(value))

        elif isinstance(value, str):
            if value == "accept":
                decisions.append(True)
            elif value == "reject":
                decisions.append(False)
            else:
                raise ValueError(f"Invalid decision: {value!r}")

        else:
            raise ValueError(f"Invalid decision: {value!r}")

    return decisions


def check_output(result, keys):
    if not isinstance(result, dict):
        raise ValueError("Skill must return a dictionary")

    for key in keys:
        if key not in result:
            raise ValueError("Missing output: " + key)

    return result


def evaluate_skill(skill, trial):
    from evaluate import (
        evaluate_remember, evaluate_guess, evaluate_certify,
        evaluate_flow, evaluate_blame, evaluate_justify,
        evaluate_choose, evaluate_fix, evaluate_spot,
        evaluate_race
    )

    # Import the selected treatment's implementation.
    implementation = importlib.import_module(skill)
    function = getattr(implementation, skill)

    if skill == "remember":
        from remember_cases import make_remember_cases
        data = make_remember_cases(trial)
        result = check_output(
            function(data["train"], k=10),
            ["best_ids", "worst_ids"]
        )
        return evaluate_remember(
            result["best_ids"], result["worst_ids"],
            data["true_best"], data["true_worst"]
        )

    if skill == "guess":
        from guess_cases import make_guess_cases
        data = make_guess_cases(trial)
        result = check_output(
            function(data["train"], data["test"]),
            ["mpg"]
        )
        return evaluate_guess(data["actual_mpg"], result["mpg"])

    if skill == "certify":
        from certify_cases import make_certify_cases
        cases = make_certify_cases(trial)
        actual = []
        predicted = []

        for case in cases:
            result = check_output(
                function(case["group_a"], case["group_b"]),
                ["different"]
            )
            if not isinstance(result["different"], bool):
                raise ValueError("Certify decision must be boolean")
            actual.append(case["different"])
            predicted.append(result["different"])

        return evaluate_certify(actual, predicted)

    if skill == "flow":
        from flow_cases import make_flow_cases
        data = make_flow_cases(trial)
        result = check_output(
            function(data["train"], data["incoming"], threshold=30),
            ["decisions"]
        )
        decisions = check_decisions(
            result["decisions"], len(data["incoming"])
        )
        return evaluate_flow(data["actual_mpg"], decisions)

    if skill == "blame":
        from blame_cases import make_blame_cases
        data = make_blame_cases(trial)
        scores = {"good": [], "poor": []}

        for case in data["cases"][:10]:
            for direction in ["good", "poor"]:
                result = check_output(
                    function(data["train"], case["car"], direction),
                    ["features"]
                )
                reference = case[
                    "good_features" if direction == "good"
                    else "poor_features"
                ]
                score = evaluate_blame(
                    reference, result["features"], k=1
                )
                scores[direction].append(score["top_k_overlap"])

        return {
            "good_top1": sum(scores["good"]) / len(scores["good"]),
            "poor_top1": sum(scores["poor"]) / len(scores["poor"]),
            "evaluation_scope": "top-feature agreement only"
        }

    if skill == "justify":
        from justify_cases import make_justify_cases
        data = make_justify_cases(trial)
        verdict_scores = []
        evidence_scores = []

        # Evaluate ten cases with both verdict types where available.
        accepts = [c for c in data["cases"] if c["verdict"] == "accept"]
        rejects = [c for c in data["cases"] if c["verdict"] == "reject"]
        selected = accepts[:5] + rejects[:5]

        for case in selected:
            result = function(
                data["train"], case["car"], case["verdict"]
            )
            score = evaluate_justify(
                case["verdict"], case["expected_features"], result
            )
            verdict_scores.append(score["verdict_correct"])
            evidence_scores.append(score["evidence_precision"])

        if not selected:
            raise ValueError("No Justify cases available")

        return {
            "verdict_accuracy": sum(verdict_scores) / len(selected),
            "evidence_precision": sum(evidence_scores) / len(selected),
            "cases_evaluated": len(selected),
            "evaluation_scope": "feature evidence; prose not validated"
        }

    if skill == "choose":
        from choose_cases import make_choose_cases
        from choose_oracle import ChooseOracle
        from data_utils import load_split, to_records

        data = make_choose_cases(trial)
        _, test = load_split(trial)
        scores = {}

        for objective in ["best", "worst"]:
            oracle = ChooseOracle(
                to_records(test),
                budget=data["budget"]
            )
            result = check_output(
                function(
                    data["train"], data["candidates"],
                    data["budget"], objective, oracle
                ),
                ["selected_id", "inspected_ids"]
            )

            # Verify the reported inspections against actual oracle calls.
            if set(result["inspected_ids"]) != set(oracle.inspected_ids):
                raise ValueError("Reported inspections differ from oracle calls")

            score = evaluate_choose(
                result["selected_id"],
                oracle.inspected_ids,
                data["true_scores"],
                data["budget"],
                objective
            )
            scores[objective] = score

        return scores

    if skill == "fix":
        from fix_cases import make_fix_cases, check_fix

        data = make_fix_cases(trial)
        costs = []
        alternatives = []
        changes_proposed = []

        if not data["cases"]:
            raise ValueError("No Fix cases available")

        for case in data["cases"]:
            result = check_output(
                function(
                    data["train"],
                    case["car"],
                    case["target"],
                    case["allowed_changes"]
                ),
                ["changes", "alternative_id"]
            )

            measurements = check_fix(data, case, result)

            costs.append(measurements["change_cost"])
            alternatives.append(
                measurements["target_met_by_alternative"]
            )
            changes_proposed.append(
                int(measurements["has_changes"])
            )

        return {
            "average_change_cost": sum(costs) / len(costs),
            "valid_alternative_rate": sum(alternatives) / len(alternatives),
            "changes_proposed_rate": (
                sum(changes_proposed) / len(changes_proposed)
            ),
            "cases_evaluated": len(data["cases"]),
            "evaluation_scope": (
                "Edit validity and replacement suitability; "
                "repair outcomes not independently validated"
            )
        }

    if skill == "spot":
        from spot_cases import make_spot_cases
        data = make_spot_cases(trial)
        result = check_output(
            function(data["train"], data["incoming"]),
            ["scores", "flags"]
        )
        if len(result["scores"]) != len(data["incoming"]):
            raise ValueError("Incorrect number of anomaly scores")
        flags = check_decisions(
            result["flags"], len(data["incoming"])
        )
        return evaluate_spot(data["actual_flags"], flags)

    if skill == "race":
        import numpy as np
        from race_cases import make_race_cases
        data = make_race_cases(trial)
        scores = {}

        for name in ["weak", "strong"]:
            expected = data[name + "_predictions"]

            def baseline(train, test):
                return list(expected)

            result = check_output(
                function(data["train"], data["test"], baseline),
                ["model_predictions", "baseline_predictions"]
            )

            returned = np.asarray(
                result["baseline_predictions"], dtype=float
            )
            if returned.shape != (len(expected),):
                raise ValueError("Incorrect baseline output shape")
            if not np.isfinite(returned).all():
                raise ValueError("Invalid baseline predictions")
            if not np.allclose(returned, expected):
                raise ValueError("Baseline predictions were changed")

            scores[name] = evaluate_race(
                data["actual_mpg"],
                result["model_predictions"],
                expected
            )

        return scores

    raise ValueError("Unknown skill")


def worker(args):
    # Put the treatment directory first so internal imports
    # like "from guess import guess" use that treatment's code.
    sys.path.insert(0, str(args.directory))
    sys.path.insert(1, str(EXPERIMENTS))

    try:
        # Keep treatment print statements out of the JSON response.
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            metrics = evaluate_skill(args.worker_skill, args.trial)

        return {
            "status": "scored",
            "metrics": metrics
        }
    except Exception as error:
        return {
            "status": "error",
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc()
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--output")
    parser.add_argument("--worker-skill", choices=SKILLS)
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.is_absolute():
        directory = ROOT / directory
    args.directory = directory.resolve()

    if not args.directory.is_dir():
        parser.error("Treatment directory does not exist")

    if not 1 <= args.trial <= 10:
        parser.error("Trial must be between 1 and 10")

    if args.worker_skill:
        result = worker(args)
        print(json.dumps(result, default=convert_number))
        return

    report = {
        "directory": str(args.directory),
        "trial": args.trial,
        "skills": {}
    }

    for skill in SKILLS:
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--directory", str(args.directory),
            "--trial", str(args.trial),
            "--worker-skill", skill
        ]

        try:
            process = subprocess.run(
                command,
                cwd=ROOT,
                text=True,
                capture_output=True,
                timeout=120
            )

            if process.returncode != 0:
                result = {
                    "status": "error",
                    "message": process.stderr[-1500:]
                }
            else:
                result = json.loads(process.stdout)

        except subprocess.TimeoutExpired:
            result = {
                "status": "timeout",
                "message": "Exceeded 120 seconds"
            }
        except Exception as error:
            result = {
                "status": "error",
                "message": str(error)
            }

        report["skills"][skill] = result
        print(f"{skill}: {result['status']}")

    output = args.output
    if output is None:
        output = (
            ROOT / "experiments" / "results"
            / f"{args.directory.name}_trial{args.trial:02d}.json"
        )
    else:
        output = Path(output)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, default=convert_number)
    )

    print("Results saved to:", output)


def convert_number(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError("Cannot serialize " + type(value).__name__)


if __name__ == "__main__":
    main()
