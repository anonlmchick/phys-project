#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

toolchain="${HOME}/.local/share/planetary-catastrophes/toolchain"
if ! command -v cmake >/dev/null && [[ -x "$toolchain/bin/cmake" ]]; then
    export PATH="$toolchain/bin:$PATH"
fi
if [[ -z ${CUDACXX:-} ]] && ! command -v nvcc >/dev/null; then
    for compiler in "$toolchain"/lib/python*/site-packages/nvidia/cu*/bin/nvcc /usr/local/cuda/bin/nvcc; do
        if [[ -x "$compiler" ]]; then
            export CUDACXX="$compiler"
            break
        fi
    done
fi

output=${1:-impact}
if [[ -e "$output" ]]; then
    printf 'Каталог %s уже существует. Укажите новое имя.\n' "$output" >&2
    exit 1
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target planetary_impact_series -j 4
exec ./build/planetary_impact_series "$output" 20000 10800
