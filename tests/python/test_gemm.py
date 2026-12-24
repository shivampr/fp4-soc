import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from reference_gemm import nvfp4_gemm


@pytest.fixture(scope="module")
def probe():
    default = Path(__file__).resolve().parents[2] / "build" / "fp4_gemm_probe"
    override = os.getenv("FP4SOC_GEMM_PROBE")
    path = Path(override).resolve() if override else default
    if not path.is_file():
        if override:
            pytest.fail(f"GEMM probe does not exist: {path}")
        pytest.skip("Build fp4_gemm_probe or set FP4SOC_GEMM_PROBE")
    return path


def cpp_gemm(probe, shape, tile, a, b):
    fields = [*shape, *tile]
    for packed, scales, global_scale in (a, b):
        fields.extend([global_scale, packed.size, *packed.flat, scales.size, *scales.flat])
    completed = subprocess.run(
        [str(probe)], input=" ".join(map(str, fields)), text=True,
        capture_output=True, check=False, timeout=10,
    )
    assert completed.returncode == 0, completed.stderr
    return np.array(completed.stdout.split(), dtype=np.uint16).reshape(shape[:2])


@pytest.mark.parametrize("seed", [0, 17, 2026])
def test_randomized_gemm_matches_reference(probe, seed):
    rng = np.random.default_rng(seed)
    shapes = [(0, 3, 1), (3, 0, 16), (3, 2, 0), (1, 1, 1), (3, 5, 15),
              (5, 3, 16), (3, 7, 17), (7, 2, 31), (4, 6, 33), (2, 4, 65)]
    shapes += [tuple(map(int, rng.integers(1, [10, 10, 80]))) for _ in range(10)]
    for m, n, k in shapes:
        blocks = (k + 15) // 16

        def operand(rows):
            packed = rng.integers(0, 256, (rows, blocks, 8), dtype=np.uint8)
            scales = rng.integers(0, 127, (rows, blocks), dtype=np.uint8)
            global_scale = np.float32(rng.uniform(0.05, 3.0))
            return packed, scales, global_scale

        a, b = operand(m), operand(n)
        expected = nvfp4_gemm(a, b, k)
        for tile in ((1, 3, 5), (11, 11, 16), (16, 16, 32)):
            np.testing.assert_array_equal(
                cpp_gemm(probe, (m, n, k), tile, a, b), expected,
                err_msg=f"seed={seed}, shape={(m, n, k)}, tile={tile}",
            )
