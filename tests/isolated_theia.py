import csv
import math
from pathlib import Path
import subprocess
import sys
import tempfile

exe, table = sys.argv[1:]
checker = Path(__file__).resolve().parents[1] / "tools" / "check_t2.py"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    speeds, profile = root / "steps.csv", root / "reference.csv"

    def run(*flags):
        with speeds.open("w") as stream:
            subprocess.run(
                [
                    exe,
                    "22000",
                    "theia",
                    "50",
                    "4",
                    "0",
                    f"--theia-file={table}",
                    f"--profile={profile}",
                    "--profile-every=10",
                    *flags,
                ],
                stdout=stream,
                check=True,
            )
        with speeds.open() as stream:
            return list(csv.DictReader(stream))

    run("--pair-omega=0.08")
    subprocess.run(
        [
            sys.executable,
            checker,
            speeds,
            profile,
            "--min-time",
            "200",
            "--particles",
            "2000",
            "--body",
            "theia",
        ],
        check=True,
    )

    free = run("--radial-probe=1")
    paired = run("--radial-probe=1", "--pair-omega=0.08")
    for column in ("max_initial_displacement_m", "max_spin_relative_speed_m_s"):
        a, b = (float(x[-1][column]) for x in (free, paired))
        if not a > 0.0 or not math.isclose(a, b, rel_tol=0.01):
            raise RuntimeError(f"{column} changed from {a} to {b}")
    if float(paired[-1]["max_initial_displacement_m"]) < 100.0:
        raise RuntimeError("radial pulse suppressed")
