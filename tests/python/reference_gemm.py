"""Untiled NumPy oracle for the simulator's ordered FP32 arithmetic."""

import numpy as np

from reference_fp4 import decode


def dequantize(packed, scales, global_scale, k):
    blocks = np.asarray(packed, dtype=np.uint8)
    nibbles = np.stack((blocks & 15, blocks >> 4), axis=-1)
    nibbles = nibbles.reshape(*blocks.shape[:2], 16)
    codes = np.asarray(scales, dtype=np.uint8)
    exponent = codes >> 3
    fraction = codes & 7
    # The probe accepts only nonnegative finite scale encodings.
    assert np.all(codes <= 126)
    values = np.where(
        exponent == 0,
        fraction * 2.0**-9,
        (1.0 + fraction / 8.0) * np.exp2(exponent.astype(np.int32) - 7),
    ).astype(np.float32)
    effective = values * np.float32(global_scale)
    return (decode(nibbles) * effective[..., None]).reshape(
        blocks.shape[0], blocks.shape[1] * 16
    )[:, :k]


def bf16_bits(values):
    binary32 = values.view(np.uint32)
    high = binary32 >> 16
    low = binary32 & 0xFFFF
    round_up = (low > 0x8000) | ((low == 0x8000) & ((high & 1) != 0))
    return (high + round_up).astype(np.uint16)


def nvfp4_gemm(a, b, k):
    left, right = dequantize(*a, k), dequantize(*b, k)
    result = np.zeros((left.shape[0], right.shape[0]), dtype=np.float32)
    for column in range(k):
        result += np.multiply.outer(left[:, column], right[:, column])
    return bf16_bits(result)
