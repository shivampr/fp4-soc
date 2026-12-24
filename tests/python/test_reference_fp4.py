import numpy as np

from reference_fp4 import decode, encode, pack


def test_all_encodings_and_signed_zero():
    decoded = decode(np.arange(16, dtype=np.uint8))
    np.testing.assert_array_equal(decoded, [0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6])
    assert not np.signbit(decoded[0])
    assert np.signbit(decoded[8])


def test_rounding_and_saturation():
    values = np.array([.25, .75, 1.25, 1.75, 100, -.25, -.75, -100], dtype=np.float32)
    np.testing.assert_array_equal(encode(values), [0, 2, 2, 4, 7, 8, 10, 15])


def test_pack():
    np.testing.assert_array_equal(pack(np.array([1, 14, 8, 7, 15], dtype=np.uint8)), [0xE1, 0x78, 0x0F])
