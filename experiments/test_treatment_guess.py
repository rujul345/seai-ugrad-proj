import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TREATMENTS = {
    "t1": Path("/tmp/csc491-t1/treatment1-run1"),
    "t2": Path("/tmp/csc491-t2/treatment2-run1"),
}


def test_treatment_guess():
    for treatment, directory in TREATMENTS.items():
        code = f"""
import sys
sys.path.insert(0, {str(ROOT / 'experiments')!r})

from guess_cases import make_guess_cases
from evaluate import evaluate_guess
from guess import guess

data = make_guess_cases(1)
result = guess(data["train"], data["test"])

assert isinstance(result, dict)
assert "mpg" in result

scores = evaluate_guess(
    data["actual_mpg"],
    result["mpg"]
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