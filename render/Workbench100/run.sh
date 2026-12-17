#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
P="${P:-python3}"
B="${B:-blender}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p geo png logs
if [ "${1:-}" != "--cameras-only" ]; then
  "$P" archive.py "${1:-../../impact-long/archive}"
  "$P" cameras.py
  g++ -std=c++17 -O3 -fPIC -ffast-math -march=native -shared nets.cpp -o nets.so
  "$P" geometry.py 3
fi
pids=()
for n in 0 1 2; do
  "$B" -b --factory-startup --python-exit-code 1 -t 3 -P workbench.py -- --stride 3 --start "$n" --force >"logs/render-$n.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}";do wait "$pid";done
"$P" assemble.py
"$P" verify.py
