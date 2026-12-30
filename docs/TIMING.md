# Functional timing model

The SystemC model uses blocking TLM-2.0 transport from independent SystemC threads. The numerical kernel executes as a host C++ function. Simulated time advances through explicit waits on memory and compute operations.

```mermaid
flowchart LR
    Host --> Bus[TLM interconnect]
    Bus --> MMIO[Control and completion]
    Bus --> DRAM[External memory]
    Bus --> SRAM[Scratchpad]
    MMIO -->|bounded command queue| Load[DMA load thread]
    Load --> Bus
    Load -->|ready FIFO| Tensor[Tensor engine]
    Tensor --> Bus
    Tensor -->|computed FIFO| Store[DMA store thread]
    Store --> Bus
    Store -->|free slot| Load
    Store -->|tile retired| Load
    Load -->|command retired| MMIO
    MMIO -->|level IRQ| Host
```

Each command is processed in M/N output tiles. For a tile with dimensions m × n, the DMA loads complete logical-K operand panels into a scratchpad slot. A panel row contains `8 * ceil(K/16)` packed bytes and `ceil(K/16)` scale bytes. The required scratchpad bytes per slot are `9 * ceil(K/16) * (m+n) + 2*m*n`. Slots also hold the BF16 output tile. The tensor kernel handles K tiling internally while maintaining ordered FP32 accumulation. Streaming K panels through SRAM would require persistent FP32 partial sums and is future work.

With double buffering, two slots are available. The DMA load thread can fill one while the tensor engine computes another. A DMA store thread writes completed tiles back to external memory, then returns the slot. The single-buffer mode uses the same pipeline with one slot, which serializes successive tiles. Command execution is in submission order; different commands do not share slots simultaneously.

The external memory and scratchpad targets each serialize their own transfers. A transfer of B bytes consumes `latency_ns + B / bytes_per_ns` in simulation, rounded to the SystemC time resolution. DMA copies incur one read and one write transaction. No bus-level arbitration latency is added beyond target contention. The tensor's modeled compute duration is `m*n*K / macs_per_ns` nanoseconds. MMIO accesses use the configured MMIO latency. Rates and delays represent user-configured analytical assumptions. The default rates are illustrative.

Counters report successful read/write bytes by memory target, total and rejected transactions, issued MACs, computed tiles, command completions and failures, rejected SUBMIT writes, command queue wait, scratch slot wait, and completion-space wait. DMA time sums elapsed copies across both DMA threads, including memory contention. Compute time sums the simulated compute waits. Overlap time counts intervals in which at least one DMA copy and compute wait are active simultaneously, counting each interval once. These counters persist across idle reset.

With `trace_transactions=true`, the interconnect records initiator binding ID (host 0, DMA 1, tensor 2), physical address, byte count, read/write command, response, and start/end simulation timestamps. Records are appended when transactions finish; elapsed intervals include target queueing. The in-memory trace grows with transaction count. File exporters and calibration are later milestones.

## Guarded direct memory access

`SocConfig::enable_dmi` defaults to false. When enabled, the interconnect obtains a standard TLM DMI descriptor from each memory target after a successful eligible transport. It caches the full physical region and checks address range and access permission before each reuse. MMIO always uses normal transport. Upstream initiators receive no raw pointer grants.

On a cache hit the interconnect uses the target's guarded direct-memory service. This skips the forward socket call while retaining payload validation, the same memory-port mutex, fixed latency, byte-dependent delay, and copy-at-completion semantics. The DMI descriptor advertises per-byte latency; the service calculates the full delay with the original bandwidth formula to avoid accumulated time-resolution rounding errors. Each accepted access still updates the interconnect's transaction and byte counters. The trace includes a `used_dmi` flag.

Memory backing allocations are stable throughout simulation. `Memory::invalidate_dmi()` emits the TLM backward invalidation callback, which clears any intersecting cached region. `set_dmi_access()` supports disabled, read-only and read/write grants and invalidates on change. Grant permissions control eligibility for the fast path; ordinary TLM permissions remain unchanged. A copied descriptor and generation check protect a transfer whose grant is revoked while waiting for port arbitration or service. The accepted transaction completes through the ordinary backing store in that case.

Counters track successful DMI hits, grants obtained and cached grants invalidated. The integration test compares all common counters and transaction trace fields between DMI and ordinary TLM, including start/end simulation times. It also checks permission changes, invalidation during a transfer, bounds, malformed payloads and fallback. The design deliberately preserves timed contention, so a wall-clock speedup requires measurement. Streaming-K DMA and timing calibration remain future work.

The transport interface follows the public [Accellera TLM-2.0 Language Reference Manual](https://www.accellera.org/images/downloads/standards/systemc/TLM_2_0_LRM.pdf). The pinned dependency is the [SystemC 3.0.1 reference implementation](https://github.com/accellera-official/systemc/tree/3.0.1).
