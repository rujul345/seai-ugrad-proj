import subprocess
import sys

from pathlib import Path


TREATMENTS = {
    "t1": Path("/tmp/csc491-t1/treatment1-run1"),
    "t2": Path("/tmp/csc491-t2/treatment2-run1"),
}

SKILLS = [
    "remember",
    "guess",
    "certify",
    "flow",
    "blame",
    "justify",
    "choose",
    "fix",
    "spot",
    "race",
]


def test_treatment_imports():
    for treatment, directory in TREATMENTS.items():
        assert directory.is_dir()

        for skill in SKILLS:
            # Each import runs in its own process.
            # This prevents imports from T1 and T2 mixing.
            code = (
                f"import {skill}; "
                f"assert callable({skill}.{skill})"
            )

            result = subprocess.run(
                [sys.executable, "-c", code],
                cwd=directory,
                capture_output=True,
                text=True,
            )

            assert result.returncode == 0, (
                f"{treatment} {skill} failed:\n"
                f"{result.stderr}"
            )