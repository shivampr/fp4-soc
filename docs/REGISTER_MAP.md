# Functional SoC register map

All MMIO operations are aligned 32-bit little-endian accesses. The host may read and write external memory using byte transfers. The address windows below are physical bus addresses. Capacity limits within the external memory and SRAM windows come from `SocConfig`.

| Address range | Target |
| --- | --- |
| 0x00000000–0x00000040 | Control registers |
| 0x10000000–0x1fffffff | External memory |
| 0x20000000–0x2fffffff | SRAM scratchpad |

| Offset | Name | Access | Meaning |
| --- | --- | --- | --- |
| 0x00 | ID | RW | Host-selected command identifier |
| 0x04 | M | RW | A rows |
| 0x08 | N | RW | B rows |
| 0x0c | K | RW | Logical reduction extent |
| 0x10 | A | RW | Packed A address |
| 0x14 | A_SCALE | RW | E4M3 A scale array address |
| 0x18 | B | RW | Packed B address |
| 0x1c | B_SCALE | RW | E4M3 B scale array address |
| 0x20 | C | RW | BF16 output address |
| 0x24 | A_GLOBAL | RW | FP32 dequantization multiplier bits |
| 0x28 | B_GLOBAL | RW | FP32 dequantization multiplier bits |
| 0x2c | SUBMIT | W | Write 1 to snapshot the descriptor and enqueue |
| 0x30 | STATUS | R | Bit 0 active command, bit 1 pending queue full, bit 2 completion available |
| 0x34 | COMPLETION_ID | R | ID at the head of the completion queue |
| 0x38 | COMPLETION_STATUS | R | Status at the head of the completion queue |
| 0x3c | ACK | W | Write 1 to remove one completion |
| 0x40 | RESET | W | Write 1 while idle to clear staging registers and completions |

The pending queue excludes the active command. A full queue rejects SUBMIT with a TLM generic error and leaves all staged registers intact for retry. An IRQ is asserted while at least one completion is available, including errors. Reading completion registers leaves the queue intact. Reading an empty completion or acknowledging an empty queue returns a command error. A full completion queue stalls retirement until ACK makes space.

Completion status codes are 0 (success), 1 (invalid descriptor), 2 (transport error), and 3 (invalid numerical scale). The descriptor must have positive dimensions, finite positive global scales, fully contained external buffers, and output disjoint from operand buffers. Invalid descriptors are completed asynchronously. Invalid numerical data can produce partial output, which the host must discard if completion status is nonzero.

RESET is rejected while a command is active or queued. Idle reset clears registers and pending completions, and IRQ deasserts on the following signal update. Memory and cumulative performance counters persist.

The host is responsible for keeping submitted inputs stable and for avoiding writes to active scratchpad slots and output regions. The functional bus exposes the SRAM window for diagnostics. A single host thread owns descriptor programming and completion acknowledgement.
