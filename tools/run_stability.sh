#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/.."
build="${1:-build}"
mkdir -p runs/verification
out="$(mktemp -d runs/verification/long-XXXXXXXX)"
printf 'Results in %s\n' "$out"
for body in earth theia; do
    if [[ $body == earth ]]; then
        n=20000
        seed=(--earth-spin=7.292115e-5 --earth-file=prem/rotating/earth-20000.txt)
        check=(--check-crust)
    else
        n=2000
        seed=(--theia-file=prem/rotating/theia-2000.txt)
        check=()
    fi
    "$build/planetary_impact_relax" 22000 "$body" 2700 4 0 "${seed[@]}" \
        --pair-omega=0.08 --profile-every=45 --profile="$out/$body-profile.csv" \
        >"$out/$body.csv" 2>"$out/$body.err" || { cat "$out/$body.err" >&2; exit 1; }
    cat "$out/$body.err"
    python3 tools/check_t2.py "$out/$body.csv" "$out/$body-profile.csv" \
        --min-time 10800 --particles "$n" --body "$body" "${check[@]}" | tee "$out/$body.log"
done
