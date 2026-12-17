import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    binary = Path(sys.argv[1])
    table = Path(sys.argv[2])
    checker = Path(__file__).resolve().parents[1] / "tools" / "check_t2.py"
    rows = [r for r in table.read_text().splitlines() if r.strip()]
    earth_count = int(rows[0].split()[0])
    even = 2 * round(earth_count * 0.55)
    omega = float(rows[0].split()[1])
    radius = max(math.hypot(*map(float, row.split()[1:3])) for row in rows[1:])
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        out_csv = d / "out.csv"
        cmd = [
            str(binary),
            str(even),
            "earth",
            "10",
            "5",
            "0",
            f"--earth-file={table}",
            f"--earth-spin={omega}",
            "--profile-every=5",
            f"--profile={d / 'profile.csv'}",
        ]
        with out_csv.open("w") as stream:
            subprocess.run(cmd, check=True, stdout=stream)
        subprocess.run(
            [
                sys.executable,
                str(checker),
                str(out_csv),
                str(d / "profile.csv"),
                "--min-time",
                "50",
            ],
            check=True,
        )
        with out_csv.open() as f:
            data = list(csv.DictReader(f))
        last = data[-1]
        disp = float(last["max_initial_displacement_m"])
        t = float(last["time_s"])
        expected = 2.0 * radius * math.sin(abs(omega) * t / 2.0)
        if not expected > 0 or not math.isclose(disp, expected, rel_tol=1e-5):
            raise SystemExit(f"spin displacement mismatch: {disp} vs {expected}")
        cmd[7] = "--earth-spin=0"
        bad = subprocess.run(cmd, capture_output=True, text=True)
        if not bad.returncode or "omega does not match" not in bad.stderr:
            raise SystemExit("mismatched omega was not rejected")


if __name__ == "__main__":
    main()
