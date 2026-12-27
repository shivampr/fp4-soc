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

## SystemC integration

The optional model uses Accellera SystemC 3.0.1, including TLM-2.0. CMake accepts the 3.0.1 release series because the upstream package also includes a release-date component (3.0.1.20241015). Use an existing installation first. Substitute the actual installation prefix if it differs.

```sh
cmake -S . -B build/systemc -DFP4SOC_BUILD_SYSTEMC=ON \
  -DCMAKE_PREFIX_PATH="$HOME/.local/systemc-3.0.1" -DCMAKE_BUILD_TYPE=Debug
cmake --build build/systemc -j2
ctest --test-dir build/systemc --output-on-failure
FP4SOC_GEMM_PROBE=build/systemc/fp4_gemm_probe python3 -m pytest -q tests/python
./build/systemc/soc_tests
```

Alternatively, set `SystemCLanguage_DIR` to the installed directory containing `SystemCLanguageConfig.cmake`.

If SystemC is missing, build the pinned release in a separate directory with C++17 and install it locally. These commands assume a network-enabled shell and CMake and GoogleTest already installed.

```sh
git clone --depth 1 --branch 3.0.1 https://github.com/accellera-official/systemc.git /tmp/fp4-soc-systemc-3.0.1
cmake -S /tmp/fp4-soc-systemc-3.0.1 -B /tmp/fp4-soc-systemc-build -DCMAKE_CXX_STANDARD=17 -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/tmp/fp4-soc-systemc-install
cmake --build /tmp/fp4-soc-systemc-build -j2
cmake --install /tmp/fp4-soc-systemc-build
cmake -S . -B build/systemc -DFP4SOC_BUILD_SYSTEMC=ON -DCMAKE_PREFIX_PATH=/tmp/fp4-soc-systemc-install -DCMAKE_BUILD_TYPE=Debug
cmake --build build/systemc -j2
ctest --test-dir build/systemc --output-on-failure
```

The integration test drives two independent SoCs in the same simulation, compares rectangular NVFP4 output against the CPU kernel, checks sequential versus overlapped buffering, and exercises address errors, descriptor rejection, command and completion backpressure, reset, interrupt acknowledgement, and malformed scale handling. It uses a bounded simulated-time watchdog. The test is registered as `SocIntegration` when the optional target is enabled.

### Local results

Validated on macOS arm64 with AppleClang 21.0.0, CMake 4.1.0, and the locally installed SystemC 3.0.1. The build used the package under `$HOME/.local/systemc-3.0.1`; no dependency downloads were required.

| Build with SystemC enabled | CTest | PyTest |
| --- | ---: | ---: |
| Debug | 18/18 | 6/6 |
| Release | 18/18 | 6/6 |
| Debug with ASan + UBSan | 18/18 | 6/6 |

The sanitizer flags instrument the project targets. The installed SystemC library was supplied separately.

For the Release and sanitizer configurations, repeat the existing-installation build commands with separate build directories (`build/systemc-release` and `build/systemc-sanitized`). Use `-DCMAKE_BUILD_TYPE=Release` for Release and `-DCMAKE_BUILD_TYPE=Debug -DFP4SOC_SANITIZERS=ON` for the sanitizer build. Point `ctest` and `FP4SOC_GEMM_PROBE` at the corresponding build directories.

The direct Debug integration run reported the following simulated times for the first command (M=4, N=5, K=17, 340 MACs, six output tiles). Elapsed time includes MMIO submission, completion polling, and acknowledgement. Both configurations returned the expected BF16 output.

| Simulated interval | Single buffer (ns) | Double buffer (ns) |
| --- | ---: | ---: |
| First command elapsed | 1523 | 967 |
| Compute | 680 | 680 |
| Summed DMA copy time | 790.070 | 884.948 |
| DMA/compute overlap | 0 | 541.316 |

These timings come from the configured functional model at 0.5 MAC/ns and the memory rates in `SocConfig`. They demonstrate the pipeline and its counters under a test workload. Hardware calibration is a subsequent milestone.
