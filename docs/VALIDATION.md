# Validation strategy

Validation is staged and dependency-aware.

1. CPU numerics: exhaustive FP4 decode, signed zero, tie and saturation vectors, packing round trips, and randomized differential tests against an independent Python/NumPy reference.
2. Functional simulator: rectangular tiled GEMM, padding, DMA bounds, reset, completion/interrupt behavior, bounded queues, backpressure, deterministic execution, and DMI equivalence.
3. Optional native GPU validation: CUDA/CUTLASS adapters will be version-pinned and will run only on detected compatible SM100/SM120 hardware. Identical packed operands, scales, layouts, dimensions, and output types will be supplied to the simulator and native GPU. Unsupported hardware is an explicit skip/error, never an emulation result. Hardware-specific scale layouts and alignment are adapter concerns.
4. Optional real-model capture: a version-pinned vLLM adapter will export selected quantized GEMM inputs, packed weights, scales, layout, dimensions, output dtype, and reference output. Captures are replayable without vLLM or a GPU. Weights are not redistributed; checkpoint licenses must be recorded by the user.

GPU timing uses CUDA events and optional Nsight Compute metrics. Calibration and validation datasets remain separate. Reports label analytical, simulated, and measured values independently.

## Current status

Milestone 2 validates the CPU arithmetic and GEMM. The C++ tests require GoogleTest. The NumPy differential suite sends identical packed inputs to the C++ test executable and the independent NumPy oracle. Three fixed seeds cover 60 shape/operand cases, each run with three tile configurations. Results are compared bit for bit as BF16, including rectangular matrices, partial blocks, and empty dimensions. GoogleTest also checks format boundaries, hand-calculated GEMM outputs, malformed operands, and a BF16 cancellation case that requires FP32 accumulation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

In a Python environment with the dependencies from `requirements-test.txt`, pass the probe path explicitly so a missing executable fails the differential suite.

```sh
python3 -m pip install -r requirements-test.txt
FP4SOC_GEMM_PROBE=build/fp4_gemm_probe python3 -m pytest -q tests/python
```

Clang and GCC builds can enable AddressSanitizer and UndefinedBehaviorSanitizer together.

```sh
cmake -S . -B build/sanitized -DCMAKE_BUILD_TYPE=Debug -DFP4SOC_SANITIZERS=ON
cmake --build build/sanitized -j2
ctest --test-dir build/sanitized --output-on-failure
FP4SOC_GEMM_PROBE=build/sanitized/fp4_gemm_probe python3 -m pytest -q tests/python
```
