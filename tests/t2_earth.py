import csv
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory() as directory:
    v = Path(directory) / "speed.csv"
    p = Path(directory) / "profile.csv"
    with v.open("w") as out:
        subprocess.run(
            [
                sys.argv[1],
                "10000",
                "earth",
                "20",
                "5",
                "0",
                "--well-balanced",
                "--stagger-shells",
                "--pulse=0.25",
                "--profile-every=10",
                f"--profile={p}",
            ],
            stdout=out,
            check=True,
        )
    checker = Path(__file__).resolve().parents[1] / "tools" / "check_t2.py"
    subprocess.run([sys.executable, checker, v, p, "--min-time", "100"], check=True)
    with v.open() as stream:
        rows = list(csv.DictReader(stream))
    if not (
        0.24 < float(rows[0]["max_spin_relative_speed_m_s"]) <= 0.25
        and float(rows[-1]["max_initial_displacement_m"]) > 1.0
    ):
        raise RuntimeError("Earth did not respond to the imposed pulse")
