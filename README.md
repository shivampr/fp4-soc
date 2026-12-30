# fp4-soc

An open-source C++17/SystemC/TLM-2.0 functional simulator for a configurable mixed-precision ML accelerator. The model is intentionally architectural and functional: it does not claim cycle accuracy and does not reproduce proprietary Blackwell implementation details.

## Current milestone

The CPU numerical library implements E2M1 packing, tiled NVFP4 GEMM with E4M3 block scales and FP32 tensor scales, and a BF16 GEMM baseline. Both paths accumulate in FP32 and return BF16. GoogleTest covers golden vectors and validation errors, and an independent NumPy reference checks the C++ NVFP4 results bit for bit.

Milestone 3 adds an optional SystemC/TLM-2.0 model with MMIO command submission, asynchronous DMA, scratchpad double buffering, bounded queues, interrupt completion, and configurable timing. The model and integration tests build with SystemC 3.0.1. The descriptor planner also has CPU-only tests.

Milestone 4 adds guarded DMI and portable NVFP4 GEMM replay. The native CUDA/CUTLASS and vLLM capture adapters target SM100 and SM120 using pinned vLLM 0.13.0. CPU and SystemC replay have been validated locally. Native GPU and real-model runs require a compatible GPU and remain pending.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

For the independent reference:

```sh
python3 -m pip install -r requirements-test.txt
FP4SOC_GEMM_PROBE=build/fp4_gemm_probe python3 -m pytest -q tests/python
```

See [docs/DESIGN.md](docs/DESIGN.md) for the numerical contract and architecture, and [docs/VALIDATION.md](docs/VALIDATION.md) for validation results and optional dependencies.

To build and run the SoC using an existing SystemC 3.0.1 installation:

```sh
cmake -S . -B build/systemc -DFP4SOC_BUILD_SYSTEMC=ON \
  -DCMAKE_PREFIX_PATH="$HOME/.local/systemc-3.0.1" -DCMAKE_BUILD_TYPE=Debug
cmake --build build/systemc -j2
ctest --test-dir build/systemc --output-on-failure
./build/systemc/soc_tests
```

Use the [validation instructions](docs/VALIDATION.md#systemc-integration) if SystemC must be installed. See the [register map](docs/REGISTER_MAP.md) and [timing model](docs/TIMING.md) for the command and timing contracts.

See [native validation and offline replay](docs/GPU_VALIDATION.md) for the optional GPU environment, layout mapping, capture format and reproduction commands.
