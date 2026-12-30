# Source provenance and publication checklist

Recovered from the existing local Terra Native 1.1 tree and matching
distribution archive. All 25 files in the recovered archive were compared
byte-for-byte with the local 1.1 tree; all matched. The source archive
is retained privately. The review candidate retains the native inference
sources, tests, adapter and local launch/benchmark scripts. No older binary
builds, updater payloads, model files, tokenizer files, notebook credentials
or historical logs containing user data are included.

Changes for this review:
- configurable CXX/NVCC and CUDA architecture, clean rebuild by default;
- little-endian and IEEE-754 compile-time requirements;
- exact requested backend binary rather than generic fallback;
- strict JSON input and close malformed HTTP connections;
- randomized test-only bearer credential;
- reproducible test script, CI definition, documentation and proposed MIT text.

References used by the recovered implementation include Inkling-2-Mini
model format and chat-template protocol. The audited schema fixture consists
of tensor names and shapes and reconstructed synthetic metadata, not weights.
Its Apache-2.0 metadata field describes the audited model, not this engine's
license. Python runtime dependencies (tokenizers, Jinja2, huggingface_hub)
and CUDA tools retain their own licenses. No dependency source is vendored.
The current package is not a legal chain-of-title determination.

Before making the repository public, the owner must confirm:
1. They have rights to publish all included source code and schema metadata.
2. The proposed MIT license and copyright notice (2026 KernelRT) are approved.
3. Any third-party attribution required by actual source provenance is added.
4. The exact reviewed archive contains no credentials or unintended data.
5. Project scope and the application's description accurately state current
   features and the actual planned open-source work.

Nothing in this candidate grants access to HUB hardware or represents a
successful POWER9 port. Do not send an application with completed-port or
distributed-inference claims until supported by actual tests.
