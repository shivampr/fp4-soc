# fp4-soc design

## Purpose and boundaries

fp4-soc will be a functional SystemC/TLM-2.0 simulator for dense mixed-precision GEMM. It is intended to make data movement, numerical behavior, queueing, and configurable timing assumptions observable to an SoC-modeling engineer. It is not cycle accurate, it is not an RTL model, and it does not reproduce proprietary Blackwell architecture or GPU ISA.

The CPU implementation covers FP4 conversion and packing, tiled NVFP4 GEMM, and a BF16 baseline. The numerical kernel establishes the contract for the future tensor engine.

## Functional SoC decomposition

```text
host driver -> MMIO registers -> TLM interconnect -> DMA -> external memory
                                      |             -> SRAM scratchpad
                                      v
                                 tensor engine -> completion/interrupt
```

The optional SystemC model uses a host driver for MMIO command submission and external memory access, independent DMA load and store threads, a tensor engine, and one or two configurable scratchpad slots. Control accepts descriptor snapshots and publishes bounded, ordered command completions with a level interrupt. The underlying CPU GEMM kernel remains independent of transport and timing. See the [register map](REGISTER_MAP.md) and [timing model](TIMING.md) for the implemented interfaces and timing assumptions, and [validation results](VALIDATION.md#systemc-integration) for the end-to-end SystemC tests.

## Numerical semantics

### E2M1 FP4

The storage nibble is `s e1 e0 m`, with value `(-1)^s * 2^(e-1) * (1 + m/2)` for nonzero normal values, where `e` is the two-bit exponent field. The all-zero magnitude is zero. Thus positive magnitudes in encoding order are `0, 0.5, 1, 1.5, 2, 3, 4, 6`; negative values are sign-bit variants. All 16 bit patterns are finite; signed zero is preserved by decode. There are no NaN or infinity encodings.

Encoding is round-to-nearest, ties-to-even among representable magnitudes, with sign applied after magnitude rounding. Values beyond 6 saturate to ±6. This is the finite E2M1 interpretation used by public NVIDIA NVFP4 documentation; the project records the exact semantics here rather than implying any private implementation detail.

### Packing

Two logical values occupy one byte. `pack_nibbles` stores the even-indexed value in bits 3:0 and the odd-indexed value in bits 7:4. Every nibble is valid E2M1.

### E4M3 block scales and operand layout

Each group of 16 FP4 values shares an E4M3 block scale. E4M3 uses one sign bit, four exponent bits with bias 7, and three fraction bits. For exponent zero the unsigned magnitude is `fraction * 2^-9`. For nonzero exponents it is `(1 + fraction/8) * 2^(exponent-7)`, except that exponent 15 with fraction 7 encodes NaN for either sign. The largest finite magnitude is 448. Conversion from FP32 rounds to nearest, ties to even, and saturates overflow and infinity to signed 448. Decode preserves signed zero.

The simulator takes A as M rows of logical K and B as N rows of logical K. Each row stores `ceil(K/16)` full blocks in K order. Packed payload and scale bytes are separate row-major buffers. Each block contributes eight packed bytes to the payload and one byte to the scale buffer. The kernel ignores lanes beyond logical K, and the output contains exactly M × N elements. This layout is the simulator's interchange format. GPU and checkpoint adapters must map their own physical layouts to it.

Each operand carries a positive finite FP32 multiplier for dequantization. An adapter whose source expresses the tensor scale as a quantization multiplier must convert it to its reciprocal. The GEMM accepts E4M3 scale bytes with a clear sign bit and a finite value, including positive zero. It also checks that each effective block scale is finite.

### GEMM arithmetic

`nvfp4_gemm` computes A × Bᵀ. It rounds `E4M3(block_scale) * global_scale` to FP32, then multiplies each decoded FP4 lane by that effective scale in FP32. Each output accumulates products in increasing logical K order, starting at positive zero. Product and addition are separate FP32 operations with the default round-to-nearest-even environment. Extreme inputs can yield IEEE FP32 infinities or NaNs. Every output converts once to BF16 using round-to-nearest, ties-to-even and is returned as a row-major 16-bit bit pattern. A zero-length reduction returns positive zero. The configurable tile extents affect traversal but preserve the reduction order, including when a K tile crosses a block boundary.

`bf16_gemm` uses the same tiled reduction and output conversion with unpacked BF16 input bit patterns. The CPU GEMM APIs consume already encoded operands. The NVFP4 format, the simulator's FP32 operation order, and a native kernel's operation order are distinct contracts.

## Timing and observability

The future simulator will have configurable memory capacity, bandwidth, latency, tile dimensions, compute throughput, queue depth, and scratchpad capacity. Timing will be analytical/event-driven assumptions around functionally correct operations, not claims about a particular GPU. Traces will use a documented event schema and export JSON/CSV and Perfetto-compatible records. Performance counters will distinguish modeled transfer time, queue wait, compute time, and overlap.

The opt-in DMI path uses target-granted cached regions and preserves address checks, access permissions, invalidation, memory arbitration and timing accounting. See [the guarded DMI design](TIMING.md#guarded-direct-memory-access).

## Public references

- [NVIDIA NVFP4 format](https://developer.nvidia.com/nvfp4)
- [NVIDIA cuDNN block scaling and quantization-scale convention](https://docs.nvidia.com/cudnn/operations/BlockScaling/)
- [OCP MX specification, including E2M1](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)
- [OCP OFP8 specification, including E4M3](https://www.opencompute.org/documents/ocp-8-bit-floating-point-specification-ofp8-revision-1-0-2023-12-01-pdf-1)
- [CUDA Math API BF16 rounding](https://docs.nvidia.com/cuda/archive/12.8.2/cuda-math-api/cuda_math_api/group__CUDA__MATH____BFLOAT16__MISC.html)

References are used for public format semantics only; the model does not claim to implement undocumented hardware behavior.
