#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
mode="${1:-cpu}"
CXX="${CXX:-g++}"
NVCC="${NVCC:-nvcc}"
CUDA_ARCH="${CUDA_ARCH:-sm_75}"
if [[ "$mode" != cpu && "$mode" != cuda ]]; then echo "usage: build.sh [cpu|cuda]" >&2; exit 2; fi
# F32 row access assumes little-endian IEEE-754; POWER9 ppc64le is the target.
# Always rebuild so architecture/compiler changes cannot silently reuse a stale binary.
target="build/terra-native-$mode"
if [[ "$mode" == cuda ]]; then
  [[ "$CUDA_ARCH" =~ ^sm_[0-9]+$ ]] || { echo 'Invalid CUDA_ARCH' >&2; exit 2; }
  "$NVCC" -O3 -std=c++17 -arch="$CUDA_ARCH" -ccbin "$CXX" -c src/native_cuda.cu -o build/native_cuda.o
  "$CXX" -O3 -std=c++17 -fopenmp -DTERRA_CUDA -c src/native.cpp -o build/native.o
  "$NVCC" -ccbin "$CXX" -Xcompiler=-fopenmp build/native.o build/native_cuda.o -o "$target.tmp"
else
  "$CXX" -O3 -std=c++17 -fopenmp src/native.cpp -o "$target.tmp"
fi
mv "$target.tmp" "$target"
ln -sfn "terra-native-$mode" build/terra-native
echo "[OK] Native $mode built"
