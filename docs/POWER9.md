# POWER9 / OpenPOWER HUB port plan

Target: Linux ppc64le IBM POWER9, with NVIDIA V100 accelerators if the HUB
provides them. Existing implementation is single-host, two-device CUDA layer
placement; multi-node distributed inference is a proposed research milestone.

## Milestone 0: inventory and build compatibility

After authorized access, record architecture, distro, GCC, CUDA toolkit,
driver, CPU topology, RAM, GPU count/memory and GPU interconnect.

```bash
uname -m
lscpu
free -h
g++ --version
nvcc --version
nvidia-smi
nvidia-smi topo -m
```

Target little-endian ppc64le. GGUF byte parsing is explicit; direct F32 row
copies still assume IEEE-754 little-endian floats, now checked at build time.
Review 64-bit offsets, mmap, alignments, OpenMP and compiler warnings.
Verify an installed CUDA toolkit supports both POWER9 and Volta, its host GCC
and the host OS. NVIDIA's archived CUDA 12.4 documentation includes POWER9;
this is a candidate, not an instruction to replace the HUB's drivers.
See https://docs.nvidia.com/cuda/archive/12.4.0/cuda-installation-guide-linux/index.html
and https://developer.nvidia.com/cuda-legacy-gpus.

## Milestone 1: native CPU correctness on POWER9

Run `bash test.sh` using the local GNU toolchain. Compare the same deterministic
fixture tokens and numerical tolerances with x86_64; investigate discrepancies
before optimization. Build with UBSan on toy fixtures. Confirm no x86-specific
compiler switches and check availability of Python tokenizer wheels (or
build dependencies from source). Acceptance: all tests pass on actual ppc64le,
with captured logs and versions. This has not yet been run.

## Milestone 2: Volta device build and parity

V100 uses compute capability 7.0. Select a supported compiler with CXX and
NVCC if necessary, then:

```bash
CUDA_ARCH=sm_70 bash build.sh cuda
build/terra-native-cuda cuda-check test
```

Requires two visible compatible GPUs today. Test independent quantized
matvec, packed MoE, grouped projections, relative/sink attention, ring-wrap,
and synthetic long attention on the actual devices. Check launch limits,
shared memory, transfer errors, V100 numeric parity vs CPU and CUDA memory
allocation failures. If only one GPU is supplied, first generalize the fixed
two-device planner and tests; do not claim the unchanged build supports it.

## Milestone 3: real model and reproducible measurements

Verify model license, checksum, tokenizer provenance and the actual GGUF
schema. Begin at 2048 context, then 8K, 32K and only if resources permit 128K.
Run real fixture-independent generation and tool roundtrip (`verify.py`
via `kaggle_launch.py --verify` with explicit local paths and context). Compare
representative native logits/tokens against a trusted reference, account for
quantization differences, and measure memory per GPU. Test actual long
prompts, not just reserved capacity. Report median and spread across five
fixed-prompt runs, prefill/decode separately, TTFT and failures. No speed
target is guaranteed.

## Milestone 4: POWER9-specific optimization

Profile CPU and device time separately. Evaluate NUMA placement, OpenMP
thread affinity, VSX-vectorized quantized dot products, CUDA transfer overhead,
and topology-aware layer placement. Compare every optimization to CPU
reference; document trade-offs and publish reproducible benchmark scripts.

## Milestone 5: distributed inference research (not implemented)

Generalize device selection and create explicit layer-shard interfaces.
Implement deterministic CPU transport on a controlled local cluster first;
design rank discovery, tensor shape validation, message framing, timeouts,
cancellation and cleanup. Evaluate MPI or NCCL only after verifying
availability on the actual POWER9 system and measuring bandwidth/latency.
Verify two-process generation against a single-host reference, then measure
throughput and failure recovery. Publish implementation, tests and results
as separate changes. This milestone is a proposal, not an available feature.

## HUB request scope

Request an authorized development allocation sufficient to build and validate
the CPU port and, if available, two V100 devices for CUDA parity. The
application must describe the real open-source work above; no commitment to
permanent personal GPU hosting is implied. Resource duration and permitted
use are governed by the HUB.
