# Validation strategy

Validation is staged and dependency-aware.

1. CPU numerics: exhaustive FP4 decode, signed zero, tie and saturation vectors, packing round trips, and randomized differential tests against an independent Python/NumPy reference.
2. Functional simulator: rectangular tiled GEMM, padding, DMA bounds, reset, completion/interrupt behavior, bounded queues, backpressure, deterministic execution, and DMI equivalence.
3. Optional native GPU validation: CUDA/CUTLASS adapters will be version-pinned and will run only on detected compatible SM100/SM120 hardware. Identical packed operands, scales, layouts, dimensions, and output types will be supplied to the simulator and native GPU. Unsupported hardware is an explicit skip/error, never an emulation result. Hardware-specific scale layouts and alignment are adapter concerns.
4. Optional real-model capture: a version-pinned vLLM adapter will export selected quantized GEMM inputs, packed weights, scales, layout, dimensions, output dtype, and reference output. Captures are replayable without vLLM or a GPU. Weights are not redistributed; checkpoint licenses must be recorded by the user.

GPU timing uses CUDA events and optional Nsight Compute metrics. Calibration and validation datasets remain separate. Reports label analytical, simulated, and measured values independently.

## Current status

Milestone 1 is CPU-only. CUDA, CUTLASS, SystemC, vLLM, and NumPy are optional and not required for the CPU build. The exact reproduction command for the current C++ tests is:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --target fp4_tests -j2
ctest --test-dir build --output-on-failure
```

The independent reference can be run after installing `requirements-test.txt` with:

```sh
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q tests/python
```
