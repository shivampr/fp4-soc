# fp4-soc

An open-source C++17/SystemC/TLM-2.0 functional simulator for a configurable mixed-precision ML accelerator. The model is intentionally architectural and functional: it does not claim cycle accuracy and does not reproduce proprietary Blackwell implementation details.

## Current milestone

Milestone 2 implements CPU E2M1 packing, tiled NVFP4 GEMM with E4M3 block scales and FP32 tensor scales, and a BF16 GEMM baseline. Both paths accumulate in FP32 and return BF16. GoogleTest covers golden vectors and validation errors, and an independent NumPy reference checks the C++ NVFP4 results bit for bit.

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

See [docs/DESIGN.md](docs/DESIGN.md) for the numerical contract and planned architecture, and [docs/VALIDATION.md](docs/VALIDATION.md) for validation boundaries and optional dependencies.
