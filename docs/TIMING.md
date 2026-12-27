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

The model uses DMI-disabled payloads. Direct memory access optimization, timing calibration, native GPU measurements and streaming-K DMA are outside this milestone.

The transport interface follows the public [Accellera TLM-2.0 Language Reference Manual](https://www.accellera.org/images/downloads/standards/systemc/TLM_2_0_LRM.pdf). The pinned dependency is the [SystemC 3.0.1 reference implementation](https://github.com/accellera-official/systemc/tree/3.0.1).
