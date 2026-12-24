"""Independent FP4 reference used by PyTest; intentionally does not import fp4soc."""

import math

import numpy as np

MAGNITUDES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def decode(nibbles):
    values = np.asarray(nibbles, dtype=np.uint8) & 0x0F
    magnitude = MAGNITUDES[values & 0x07]
    return np.where((values & 0x08) != 0, -magnitude, magnitude).astype(np.float32)


def encode(values):
    values = np.asarray(values, dtype=np.float32)
    if np.any(np.isnan(values)):
        raise ValueError("FP4 has no NaN encoding")
    result = np.empty(values.shape, dtype=np.uint8)
    for index in np.ndindex(values.shape):
        value = float(values[index])
        negative = math.copysign(1.0, value) < 0.0
        magnitude = abs(value)
        distances = np.abs(MAGNITUDES.astype(np.float64) - magnitude)
        best = np.flatnonzero(distances == distances.min())
        # Magnitude code parity is the ties-to-even rule for the ordered set.
        code = int(best[0] if best[0] % 2 == 0 else best[1]) if len(best) > 1 else int(best[0])
        result[index] = code | (0x08 if negative else 0)
    return result


def pack(nibbles):
    nibbles = np.asarray(nibbles, dtype=np.uint8) & 0x0F
    out = np.zeros((nibbles.size + 1) // 2, dtype=np.uint8)
    pair_count = nibbles.size // 2
    if pair_count:
        out[:pair_count] = nibbles[0 : 2 * pair_count : 2] | (nibbles[1 : 2 * pair_count : 2] << 4)
    if nibbles.size % 2:
        out[-1] = nibbles[-1]
    return out
