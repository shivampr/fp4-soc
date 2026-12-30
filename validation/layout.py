"""CPU-side packing and the public 128-row by four-scale CUTLASS layout."""

import numpy as np

from .case import round_up


def _offsets(rows, blocks):
    r = np.arange(rows, dtype=np.int64)[:, None]
    k = np.arange(blocks, dtype=np.int64)[None, :]
    tiles_k = round_up(blocks, 4) // 4
    return ((r // 128 * tiles_k + k // 4) * 512
            + (r % 32) * 16 + (r % 128 // 32) * 4 + k % 4)


def swizzle(scales):
    rows, blocks = scales.shape
    result = np.zeros((round_up(rows, 128), round_up(blocks, 4)), dtype=np.uint8)
    result.ravel()[_offsets(rows, blocks)] = scales
    return result


def unswizzle(scales, rows, blocks):
    if scales.dtype != np.uint8 or scales.shape != (round_up(rows, 128), round_up(blocks, 4)):
        raise ValueError("unexpected physical scale layout")
    return scales.ravel()[_offsets(rows, blocks)]


def align_operand(packed, scales, k, rows_aligned, k_aligned):
    """Zero all out-of-domain lanes and add native alignment padding."""
    rows = packed.shape[0]
    aligned = np.zeros((rows_aligned, k_aligned // 2), dtype=np.uint8)
    logical_bytes = (k + 1) // 2
    aligned[:rows, :logical_bytes] = packed[:, :logical_bytes]
    if k % 2:
        aligned[:rows, logical_bytes - 1] &= 0x0F
    block_scales = np.zeros((rows_aligned, k_aligned // 16), dtype=np.uint8)
    block_scales[:rows, :scales.shape[1]] = scales
    return aligned, swizzle(block_scales)
