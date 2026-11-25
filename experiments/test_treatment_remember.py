import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TREATMENTS = {
    "t1": Path("/tmp/csc491-t1/treatment1-run1"),
    "t2": Path("/tmp/csc491-t2/treatment2-run1"),
}


def test_treatment_remember():
    for treatment, directory in TREATMENTS.items():
        code = f"""
import sys
sys.path.insert(0, {str(ROOT / 'experiments')!r})

from remember_cases import make_remember_cases
from evaluate import evaluate_remember
from remember import remember

data = make_remember_cases(1)
result = remember(data["train"], k=10)

assert isinstance(result, dict)
assert "best_ids" in result
assert "worst_ids" in result

scores = evaluate_remember(
    result["best_ids"],
    result["worst_ids"],
    data["true_best"],
    data["true_worst"]
)

print(scores)
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert result.returncode == 0, (
            f"{treatment} failed:\n{result.stderr}"
        )

        print(treatment, result.stdout)