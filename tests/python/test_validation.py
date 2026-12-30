import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from validation.capture_vllm import canonical_capture
from validation.case import GemmCase, compare, cpp_output
from validation.layout import align_operand, swizzle, unswizzle
from validation.native import NativeUnavailable, require_native
from validation.replay import synthetic


def test_scale_layout_offsets_and_roundtrip():
    scales = np.arange(130 * 5, dtype=np.int64).astype(np.uint8).reshape(130, 5)
    physical = swizzle(scales)
    assert physical.shape == (256, 8)
    # Public 128x4 tile layout: row 32 maps to byte 4, row 1 to 16,
    # and the next K tile starts at byte 512.
    for row, block, offset in [(32, 0, 4), (1, 0, 16), (127, 3, 511),
                               (0, 4, 512), (128, 0, 1024), (129, 4, 1552)]:
        assert physical.ravel()[offset] == scales[row, block]
    np.testing.assert_array_equal(unswizzle(physical, 130, 5), scales)
    assert physical.ravel()[513] == 0


def test_alignment_clears_poisoned_padding():
    packed = np.full((3, 16), 0xFF, dtype=np.uint8)
    scales = np.full((3, 2), 0x38, dtype=np.uint8)
    a, sf = align_operand(packed, scales, 17, 32, 64)
    assert a.shape == (32, 32)
    np.testing.assert_array_equal(a[:3, :8], 0xFF)
    np.testing.assert_array_equal(a[:3, 8], 0x0F)
    assert not np.any(a[:3, 9:])
    assert not np.any(a[3:])
    logical = unswizzle(sf, 32, 4)
    np.testing.assert_array_equal(logical[:3, :2], scales)
    assert not np.any(logical[:3, 2:])
    assert not np.any(logical[3:])


def test_capture_roundtrip_and_tolerance(tmp_path):
    case = synthetic(3, 5, 32, 42)
    reference = np.full((3, 5), 0x3F80, dtype=np.uint16)
    captured = canonical_capture(
        case.a_packed, case.b_packed, swizzle(case.a_scales), swizzle(case.b_scales),
        2.0, 4.0, 0.125, reference, {"kind": "synthetic_fixture"},
    )
    path = tmp_path / "fixture.npz"
    captured.save(path)
    with pytest.raises(FileExistsError):
        captured.save(path)
    loaded = GemmCase.load(path)
    assert loaded.a_global == 0.5 and loaded.b_global == 0.25
    assert loaded.native_alpha == 0.125
    np.testing.assert_array_equal(loaded.a_packed, case.a_packed)
    np.testing.assert_array_equal(loaded.b_scales, case.b_scales)
    np.testing.assert_array_equal(loaded.reference, reference)
    assert compare(reference, loaded.reference, 0, 0)["passed"]
    wrong = reference.copy()
    wrong[0, 0] = 0x4000
    assert compare(wrong, reference)["failures"] == 1
    loaded.a_scales[0, 0] = 0x7F
    with pytest.raises(ValueError, match="scale bytes"):
        loaded.validate()


def test_offline_replay_matches_cpu_and_soc(tmp_path):
    root = Path(__file__).resolve().parents[2]
    cpu = Path(os.getenv("FP4SOC_GEMM_PROBE", root / "build/fp4_gemm_probe"))
    if not cpu.is_file():
        pytest.skip("build the CPU probe")
    case = synthetic(3, 5, 17, 7)
    case.reference = cpp_output(case, cpu)
    path = tmp_path / "replay.npz"
    case.save(path)
    loaded = GemmCase.load(path)
    np.testing.assert_array_equal(cpp_output(loaded, cpu, (2, 3, 7)), case.reference)
    soc = os.getenv("FP4SOC_SOC_PROBE")
    if soc:
        for dmi in (False, True):
            np.testing.assert_array_equal(cpp_output(loaded, soc, (2, 3, 7), dmi=dmi),
                                          case.reference)


def test_native_rejects_unsupported_capability(monkeypatch):
    monkeypatch.setattr("validation.native.importlib.metadata.version", lambda _: "0.13.0")
    cuda = SimpleNamespace(is_available=lambda: True, set_device=lambda _: None,
                           get_device_capability=lambda _: (8, 0))
    fake = SimpleNamespace(__version__="2.9.0", cuda=cuda, version=SimpleNamespace(cuda="12.9"),
                           device=lambda _: SimpleNamespace(type="cuda"))
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(NativeUnavailable, match="SM100 or SM120"):
        require_native("cuda:0")
