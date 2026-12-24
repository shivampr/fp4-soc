# fp4-soc

An open-source C++17/SystemC/TLM-2.0 functional simulator for a configurable mixed-precision ML accelerator. The model is intentionally architectural and functional: it does not claim cycle accuracy and does not reproduce proprietary Blackwell implementation details.

## Current milestone

Milestone 1 is CPU-only E2M1 FP4 arithmetic and nibble packing, with GoogleTest/CTest tests and an independent Python/NumPy reference. SystemC/TLM, block-scaled GEMM, DMA, GPU adapters, and model capture are staged in [ROADMAP.md](ROADMAP.md).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build --target fp4_tests -j2
ctest --test-dir build --output-on-failure
```

For the independent reference:

```sh
python3 -m pip install -r requirements-test.txt
python3 -m pytest -q tests/python
```

See [docs/DESIGN.md](docs/DESIGN.md) for the numerical contract and planned architecture, and [docs/VALIDATION.md](docs/VALIDATION.md) for validation boundaries and optional dependencies.
