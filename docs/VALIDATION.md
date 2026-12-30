# Validation record — review candidate

Executed locally for this package in an x86_64 Debian 13 environment with
GCC 14.2.0, Python 3.12.16 and OpenMP. No GPU or nvcc was available.
These are fresh runs; not copied from an older release.

## Results

| Check | Result |
|---|---|
| Clean CPU C++17/OpenMP build | PASS |
| Native toy graph, deterministic greedy generation, prompt-dependent samples | PASS |
| GGUF truncation, invalid token/mapping and context-overflow rejection | PASS |
| Local HTTP models, bearer rejection, native completion, SSE, usage, persistent worker | PASS |
| Malformed JSON/non-finite input rejection, subsequent HTTP response | PASS |
| Tool-channel parsing and tool history normalization | PASS (synthetic messages) |
| Prefix reuse vs full recomputation | PASS (toy graph) |
| 704-tensor layout, 48 visits at 131072/262144 configured capacity | PASS (sparse synthetic schema, not weights or long prompts) |
| Invalid quantization, head geometry, tensor shape | PASS (rejected) |
| Quantization/matrix-vector/MoE numerical checks | PASS (33 CPU checks) |
| RMS, FP16, KV cache, sliding window, routing and attention units | PASS (synthetic geometry) |
| CUDA host C++ integration compilation | PASS (object only) |
| Python syntax | PASS |
| UBSan native toy generation, three requests | PASS (no UBSan diagnostic) |
| CUDA device compilation and kernel parity | NOT RUN |
| Actual 26B checkpoint generation and quality | NOT RUN |
| Effective 128K recall and real model tool roundtrip | NOT RUN |
| POWER9/V100 build, performance, and multi-node tests | NOT RUN |

The included test output contains timings of synthetic workloads. They are
not benchmarks of the trained model. The sparse schema file was generated
from previously audited metadata and contains zero-filled tensor data;
the 704/704 match is only a structural test.

## Reproduce

```bash
bash test.sh
g++ -O1 -g -std=c++17 -fopenmp -fsanitize=undefined \
  -fno-sanitize-recover=all src/native.cpp -o build/terra-ubsan
printf '1 2 3\nREQ 4 0 1 1 2 3 7 8\nREQ 4 0 1 1 2 9\n' | \
  OMP_NUM_THREADS=2 build/terra-ubsan generate \
  tests/fixture.gguf tests/fixture.map 128 4 0 1 999
```

Both local commands returned exit status 0. See test-output.txt for the
complete first command's output. No actual model or GPU throughput is
reported as a result of this validation.
