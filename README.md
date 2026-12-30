# Terra Inference Engine

Experimental native C++17 inference engine for the Inkling-2-Mini
`inkling2_loop` GGUF architecture. Based on the existing Terra Native 1.1
source tree, with optional CUDA kernels and an OpenAI-style HTTP adapter.
This is an **initial open-source development release**, not a production service or an established
distributed inference implementation.

## What exists

- Native GGUF reader, bounds checks, quantized matrix-vector operations,
  expert routing, looped layer traversal, relative attention and KV caches.
- Scalar/OpenMP CPU reference path and experimental CUDA C++ backend with
  whole-layer placement across two GPUs, grouped projections and fused MoE.
- Local Python API adapter: bearer authentication, single active native worker,
  chat completions, streaming, usage and timing fields, tool-message parsing.
  The client must execute tools itself; the server does not execute them.
- Synthetic numerical, graph, cache, schema and HTTP integration tests.

The engine does not invoke llama.cpp, vLLM or another remote inference service.
Tokenizer assets are supplied separately. It supports a specific model layout
rather than arbitrary GGUF models. Distributed inference across machines,
POWER9 validation, full-context recall and current-revision real-model quality
are **not yet demonstrated**.

## Quick start: CPU development tests

Requirements: Linux little-endian (64-bit), GCC with C++17 and OpenMP,
Python 3.9+ and Bash. No model download, GPU, API key, network access or
third-party Python packages are needed for the CPU test suite.

```bash
bash test.sh
```

The schema test creates a temporary sparse file with a large logical size
(about 17.5 GB but only metadata physically written); use a filesystem with
sparse-file support. The fixture generation and HTTP tests execute actual
native forward/sample operations on toy weights. They do not measure real
LLM accuracy or speed.

See [validation results](docs/VALIDATION.md) for the actual run and its limits.

## Inspect or serve your own model

Obtain a compatible GGUF and matching tokenizer/config/template from their
respective publishers, complying with their terms. No weights, proprietary
credentials or tokenizer files are included in this repository.

```bash
bash build.sh cpu
build/terra-native-cpu audit /path/to/model.gguf
build/terra-native-cpu validate /path/to/model.gguf - 2048
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
read -r -s -p 'Terra API key (16+ characters): ' TERRA_API_KEY
echo
export TERRA_API_KEY
python server.py --model /path/to/model.gguf \
  --tokenizer /path/to/tokenizer --context 2048 --max-output 256 \
  --threads 8 --host 127.0.0.1 --port 8081
```

```bash
curl --fail http://127.0.0.1:8081/v1/chat/completions \
  -H "Authorization: Bearer ${TERRA_API_KEY}" \
  -H 'Content-Type: application/json' \
  -d '{"model":"terra-native","messages":[{"role":"user","content":"Hello"}],"max_tokens":32,"temperature":0}'
```

The real 26B checkpoint requires significant memory and CPU inference may be
very slow. Begin with short context. `validate` on CPU checks schema, not
numerical parity. Keep the API on localhost; it is not a hardened public
service, has no TLS, and supports one concurrent generation.

## Experimental CUDA

Build CUDA separately from CPU. The current implementation expects two
visible CUDA devices (ordinals 0 and 1) and enough free memory on each.
It fails rather than silently substituting CPU for a requested GPU backend.

```bash
CUDA_ARCH=sm_75 bash build.sh cuda     # Turing T4
build/terra-native-cuda cuda-check test
```

For a V100 target, use `CUDA_ARCH=sm_70` with a compatible CUDA toolkit and
host compiler, subject to actual device validation. Then run the server as
above with `--cuda`. The optional `kaggle_launch.py` prepares a local
checkpoint, can download only tokenizer assets if missing, and supports
`--smoke` and `--verify`. Run it with explicit local model/tokenizer paths
outside Kaggle. See [POWER9 port plan](docs/POWER9.md).

## Benchmarking

With the server running and its key set in the environment:

```bash
python benchmark.py --tokens 128 --prompt 'Explain TCP and UDP.'
```

Report model hash, compiler, hardware, context capacity, actual prompt/output
tokens, native prefill/decode timings, TTFT, peak memory and measured failures.
Never equate fixture throughput, token capacity or schema compatibility with
real-model performance. No measured current-revision GPU speed is claimed.

## License and contribution

The engine is released under the MIT license (copyright 2026 KernelRT). Model weights and tokenizer
assets have separate terms and are not redistributed. See
[provenance and publication review](docs/PROVENANCE.md).
