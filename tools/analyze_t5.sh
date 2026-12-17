#!/usr/bin/env bash

set -euo pipefail
: "${BUILD:?Set BUILD to the compiled planetary binaries directory}"
PYTHON=${PYTHON:-python3}
series=${1:?Parent of the low and high run directories required}
out=$series/results
mkdir -p "$out"
for name in low high; do
    run=$series/$name
    n=10000
    if [[ $name == high ]]; then n=20000; fi
    "$BUILD/planetary_impact_balance" "$run/archive" > "$run/independent.csv"
    "$PYTHON" tools/check_t3.py "$run" "$run/independent.csv" --earth "$n" --seconds 46800 > "$run/check.log"
    "$PYTHON" tools/classify_impact.py "$run" "$out/$name"
    "$PYTHON" tools/track_impact.py "$out/$name"
done
"$PYTHON" tools/impact_phases.py "$series"
"$PYTHON" tools/check_t5.py "$out"
