import argparse
import json
from pathlib import Path

from classify_impact import between, classify, measure, frames, write_csv, check_barrier
from check_t5 import compare, validate_pair


def phased(run, summary):
    meta = json.loads((run / "archive/manifest.json").read_text())
    if not meta["complete"] or meta["physics_key"] != summary["physics_key"]:
        raise ValueError("Unexpected run")
    tc = summary["contact_s"]
    for offset in (10800, 21600, 32400, 43200):
        target = tc + offset
        i = int(target // 120)
        (_, ta, a), (_, tb, b) = frames(run, indices={i, i + 1}, verify=True)
        if not ta <= target < tb:
            raise ValueError("Missing bracketing frame")
        particles = between(a, b, (target - ta) / (tb - ta))
        data = classify(particles)
        row = measure(target, tc, particles, data)
        check_barrier(particles, data[0], data[5])
        yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, help="Parent of low, high, results directories")
    root = parser.parse_args().runs
    out = root / "results"
    a, b = [json.loads((out / tag / "summary.json").read_text()) for tag in ("low", "high")]
    validate_pair(a, b)
    rows = []
    for left, right in zip(phased(root / "low", a), phased(root / "high", b), strict=True):
        rows.append(compare(f"contact-{round(left['after_contact_s']/3600)}h", left, right))
    write_csv(out / "milestones.csv", rows)
