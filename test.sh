#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2
CXX="${CXX:-g++}"
bash build.sh cpu
"$CXX" -O3 -std=c++17 -fopenmp src/main.cpp -o build/terra-cpu
"$CXX" -O3 -std=c++17 src/inkling_test.cpp -o build/cache-test
python3 tests/run.py
python3 tests/upgrade_checks.py
python3 tests/audit_schema.py
python3 tests/quant_checks.py
build/cache-test
# Check host integration separately, without claiming to compile CUDA kernels.
"$CXX" -std=c++17 -fopenmp -DTERRA_CUDA -c src/native.cpp -o build/native-host-check.o
python3 -m compileall -q server.py benchmark.py kaggle_launch.py smoke.py verify.py tests
echo '[PASS] CPU and host integration checks (CUDA device code not built)'
