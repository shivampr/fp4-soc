# Native GPU validation and offline replay

## Dependencies and support

The optional native adapter calls the actual CUDA/CUTLASS custom operation provided by vLLM **0.13.0**, whose upstream build pins CUTLASS **v4.2.1**. This reuses the open-source dispatch for both SM100 and SM120 without loading a model for synthetic validation. Python dependency versions are in `requirements-gpu.txt`. Use a Linux NVIDIA CUDA environment, a compatible driver, and a Python 3.11 or 3.12 virtual environment. The release's default wheels target CUDA 12.9.

```sh
python3 -m venv .venv-gpu
. .venv-gpu/bin/activate
python -m pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu129
```

Only compute capabilities 10.0 and 12.0 are accepted. The adapter checks the installed vLLM and PyTorch versions, CUDA availability and the CUTLASS capability query before invoking the operator. Missing prerequisites exit with code 2. A compiled kernel or runtime failure is an error. There is no emulated fallback. The actual dispatch and CUDA event timings require native hardware validation.

Public references: [vLLM v0.13.0 native FP4 dispatch](https://github.com/vllm-project/vllm/blob/v0.13.0/csrc/quantization/fp4/nvfp4_scaled_mm_entry.cu), [vLLM dependency build](https://github.com/vllm-project/vllm/blob/v0.13.0/CMakeLists.txt), [vLLM CUDA installation](https://github.com/vllm-project/vllm/blob/v0.13.0/docs/getting_started/installation/gpu.cuda.inc.md).

## Identical operands and scale layout

The interchange representation is A as M-by-K and B as N-by-K, row-major along K with the even element in the low nibble. Scale arrays contain one nonnegative finite E4M3 byte per complete or partial 16-element block, and each operand has a separate FP32 dequantization multiplier. The output is M-by-N BF16 bit patterns. The native adapter rounds N and K up to multiples of 32, clears out-of-domain FP4 lanes (including the unused high nibble for odd K), zero-fills added rows and scales, and crops the output to logical N.

SM100 and SM120 use a 128-row × 4-scale physical tile. For the scale at row r and block-column s, the tile offset is

```text
tile = (r // 128) * ceil(scale_columns / 4) + s // 4
offset = 512 * tile + 16 * (r % 32) + 4 * ((r % 128) // 32) + s % 4
```

The physical scale array has padded rows and columns. CPU tests check known offsets, multiple tiles, inverse mapping and poisoned padding. The GPU receives the original FP4 and E4M3 codes with the described alignment extension. Its FP32 epilogue alpha is the product of the two dequantization multipliers or the actual alpha recorded by the capture. The CPU simulator applies the two scales before multiplication and accumulates in logical K order. Native reduction order and alpha rounding can therefore differ.

References: [CUTLASS Blackwell scale-factor layout](https://github.com/NVIDIA/cutlass/blob/v4.2.1/media/docs/cpp/blackwell_functionality.md), [cuBLAS 12.8.1 documentation, 1D block scaling layout](https://docs.nvidia.com/cuda/archive/12.8.1/pdf/CUBLAS_Library.pdf).

## Run synthetic native validation

Build the CPU probe with the usual CMake commands, or build the optional SystemC probe as described in [VALIDATION.md](VALIDATION.md#systemc-integration). Run the same commands on an SM100 and SM120 host with the pinned Python environment.

```sh
python -m validation.replay --synthetic 32 64 128 --seed 42 \
  --probe build/fp4_gemm_probe --native --device cuda:0
python -m validation.replay --synthetic 3 5 17 --seed 17 \
  --probe build/systemc/fp4_soc_probe --dmi --native --device cuda:0
```

The JSON output includes capability, GPU name, CUDA and library versions, aligned shape, mean CUDA event latency, comparison results and tolerances. Three warmups and twenty timed iterations are the defaults. Timings cover the repeated native operation, including launch gaps, and exclude operand transfer and layout conversion. An optional external Nsight Compute run can collect hardware metrics using the installed tool:

```sh
ncu --target-processes all --set basic --export fp4-native \
  python -m validation.replay --synthetic 32 64 128 \
  --probe build/fp4_gemm_probe --native --warmup 0 --iterations 1
```

For native comparisons the provisional per-element criterion is `abs(actual-reference) <= 0.125 + 0.02*abs(reference)` on the decoded BF16 values. The absolute tolerance accommodates cancellation near zero and BF16 rounding. Both tolerances are command-line options. The report includes failed element count, maximum absolute error and exact BF16 match count. Nonfinite outputs are errors. Tolerances are initial validation criteria and have not been calibrated against native hardware.

## Real-model capture

The example checkpoint is [RedHatAI/Qwen3-8B-NVFP4](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4/tree/ade3d72649aee1467cd1f0cd374c72f0960b0832), pinned to revision `ade3d72649aee1467cd1f0cd374c72f0960b0832`. Its model card identifies the checkpoint license as Apache-2.0 and documents compressed-tensors FP4 weights and activations. The capture uses the user's installed checkpoint and compatible single NVIDIA GPU. Follow the checkpoint's license and usage terms.

```sh
mkdir -p captures
python -m validation.capture_vllm --layer model.layers.0.mlp.down_proj \
  --output captures/qwen-down-proj.npz
```

The adapter forces the native CUTLASS backend, single-process execution and eager mode. Its hook is installed after engine initialization and intercepts one selected compressed-tensors NVFP4 call during generation. The actual packed activations, packed weights, swizzled scale inputs and pre-bias BF16 output are captured at the native GEMM boundary. The scales are converted to the canonical logical layout using the inverse swizzle. Quantization multipliers are inverted for the simulator, and the actual native alpha and source scale convention are recorded. No checkpoint tensors or captured files are distributed with the repository. The Git ignore rules exclude capture directories and NPZ files.

Source: [pinned compressed-tensors scheme](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py). The actual capture hook and selected checkpoint have not been executed locally.

## Offline replay

The versioned NPZ archive contains numeric arrays and JSON metadata (loaded with pickle disabled). Metadata records dimensions, encoding/layout, tensor multipliers, optional native alpha, BF16 output dtype and provenance. Reference bits are optional for synthetic inputs and required for reference comparison. Captures include actual kernel output, with no bias. No GPU, PyTorch or vLLM is needed for replay.

```sh
python -m validation.replay --case captures/qwen-down-proj.npz \
  --probe build/fp4_gemm_probe
python -m validation.replay --case captures/qwen-down-proj.npz \
  --probe build/systemc/fp4_soc_probe --dmi --timeout 900
```

The SystemC replay probe allocates external memory and scratch slots from case dimensions and the selected tile size within the model address windows. The optional `--tile M N K` and `--timeout` flags control the functional replay workload. Large layers can be slow on a scalar CPU, and the SoC probe requires the complete logical K panels to fit in SRAM.

To exercise the archive round trip without a checkpoint or GPU:

```sh
mkdir -p captures
python -m validation.replay --synthetic 3 5 17 --probe build/fp4_gemm_probe \
  --save captures/synthetic.npz
python -m validation.replay --case captures/synthetic.npz \
  --probe build/systemc/fp4_soc_probe --dmi --atol 0 --rtol 0
```

The first command labels its reference as C++ functional simulation. Only a successful native run or capture can produce a reference with native GPU provenance.
