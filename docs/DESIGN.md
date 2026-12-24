# fp4-soc design

## Purpose and boundaries

fp4-soc will be a functional SystemC/TLM-2.0 simulator for dense mixed-precision GEMM. It is intended to make data movement, numerical behavior, queueing, and configurable timing assumptions observable to an SoC-modeling engineer. It is not cycle accurate, it is not an RTL model, and it does not reproduce proprietary Blackwell architecture or GPU ISA.

The implementation will grow in milestones. Milestone 1 contains only CPU numerics and independent vectors so that the numerical contract is stable before transport and timing are introduced.

## Planned decomposition

```text
host driver -> MMIO registers -> TLM interconnect -> DMA -> external memory
                                      |             -> SRAM scratchpad
                                      v
                                 tensor engine -> completion/interrupt
```

The host driver submits descriptors through MMIO. DMA moves packed operands and scales into scratchpad buffers. A tensor engine consumes tiles, performs block-scaled GEMM with FP32 accumulation, and writes BF16 or other selected output. Completion is observable through a bounded command queue and interrupt status. Each component will expose functional interfaces separately from timing parameters.

## Numerical semantics

### E2M1 FP4

The storage nibble is `s e1 e0 m`, with value `(-1)^s * 2^(e-1) * (1 + m/2)` for nonzero normal values, where `e` is the two-bit exponent field. The all-zero magnitude is zero. Thus positive magnitudes in encoding order are `0, 0.5, 1, 1.5, 2, 3, 4, 6`; negative values are sign-bit variants. All 16 bit patterns are finite; signed zero is preserved by decode. There are no NaN or infinity encodings.

Encoding is round-to-nearest, ties-to-even among representable magnitudes, with sign applied after magnitude rounding. Values beyond 6 saturate to ±6. This is the finite E2M1 interpretation used by public NVIDIA NVFP4 documentation; the project records the exact semantics here rather than implying any private implementation detail.

NVFP4 block scaling will use groups of 16 FP4 values, an FP8 E4M3 block scale per group, and a separately represented global scale. The exact E4M3 finite encoding and scale composition will be added with the block-GEMM milestone and tested against public MX/FP8 references. No scale semantics are silently inferred from a GPU kernel.

### Packing

Two logical values occupy one byte. `pack_nibbles` stores the even-indexed value in bits 3:0 and the odd-indexed value in bits 7:4. `unpack_nibbles` is the inverse and rejects no bit pattern because every nibble is valid E2M1.

## Timing and observability

The future simulator will have configurable memory capacity, bandwidth, latency, tile dimensions, compute throughput, queue depth, and scratchpad capacity. Timing will be analytical/event-driven assumptions around functionally correct operations, not claims about a particular GPU. Traces will use a documented event schema and export JSON/CSV and Perfetto-compatible records. Performance counters will distinguish modeled transfer time, queue wait, compute time, and overlap.

DMI will be introduced only after baseline TLM access checks and timing accounting pass equivalence tests. Every DMI region will retain bounds, permissions, invalidation, and timing updates.

## Public references

- NVIDIA, *NVIDIA NVFP4: A New FP4 Data Format for Efficient and Accurate Neural Network Inference*, 2025, https://developer.nvidia.com/blog/nvfp4-flexible-fp4-precision-for-optimized-ai-inference/
- OCP Microscaling Formats (MX) Specification, https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
- IEEE 754-2019, *Standard for Floating-Point Arithmetic* (rounding terminology and BF16 context; BF16 itself is specified by publicly available vendor documentation).

References are used for public format semantics only; the model does not claim to implement undocumented hardware behavior.
