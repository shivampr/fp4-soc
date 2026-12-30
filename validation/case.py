"""Portable NVFP4 operand and BF16 result format (NumPy only)."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

SCHEMA = "fp4soc.nvfp4.v1"


def round_up(value, alignment):
    return ((value + alignment - 1) // alignment) * alignment


@dataclass
class GemmCase:
    m: int
    n: int
    k: int
    a_packed: np.ndarray
    b_packed: np.ndarray
    a_scales: np.ndarray
    b_scales: np.ndarray
    a_global: float
    b_global: float
    reference: np.ndarray | None = None
    provenance: dict = field(default_factory=dict)
    native_alpha: float | None = None

    def validate(self):
        if any(type(dim) is not int or dim <= 0 for dim in (self.m, self.n, self.k)):
            raise ValueError("positive integer GEMM dimensions required")
        blocks = round_up(self.k, 16) // 16
        for rows, packed, scales, global_scale in (
            (self.m, self.a_packed, self.a_scales, self.a_global),
            (self.n, self.b_packed, self.b_scales, self.b_global),
        ):
            if packed.dtype != np.uint8 or packed.shape != (rows, blocks * 8):
                raise ValueError("invalid packed operand shape or dtype")
            if scales.dtype != np.uint8 or scales.shape != (rows, blocks):
                raise ValueError("invalid scale shape or dtype")
            if np.any(scales > 126):
                raise ValueError("scale bytes must encode nonnegative finite E4M3")
            if not np.isfinite(np.float32(global_scale)) or np.float32(global_scale) <= 0:
                raise ValueError("global scale must be positive finite FP32")
        if self.reference is not None and (
            self.reference.dtype != np.uint16 or self.reference.shape != (self.m, self.n)
        ):
            raise ValueError("invalid BF16 reference shape or dtype")
        if self.native_alpha is not None and (
            not np.isfinite(np.float32(self.native_alpha)) or np.float32(self.native_alpha) <= 0
        ):
            raise ValueError("invalid native alpha")
        if self.native_alpha is not None and not np.isclose(
            float(self.native_alpha),
            float(np.float32(self.a_global)) * float(np.float32(self.b_global)),
            rtol=1e-6, atol=0,
        ):
            raise ValueError("native alpha does not match the tensor scales")
        if not isinstance(self.provenance, dict):
            raise ValueError("provenance must be a JSON object")
        return self

    def save(self, path):
        self.validate()
        metadata = dict(schema=SCHEMA, m=self.m, n=self.n, k=self.k,
                        layout="row_major_k_blocks16_low_nibble_first",
                        scale_layout="row_major_e4m3", output_dtype="bf16",
                        a_global=float(np.float32(self.a_global)),
                        b_global=float(np.float32(self.b_global)),
                        native_alpha=None if self.native_alpha is None else
                        float(np.float32(self.native_alpha)),
                        provenance=self.provenance)
        arrays = dict(metadata=np.array(json.dumps(metadata, allow_nan=False)),
                      a_packed=self.a_packed, b_packed=self.b_packed,
                      a_scales=self.a_scales, b_scales=self.b_scales)
        if self.reference is not None:
            arrays["reference"] = self.reference
        # Exclusive creation prevents accidental replacement of captures.
        with Path(path).open("xb") as output:
            np.savez_compressed(output, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            meta = json.loads(arrays["metadata"].item())
            if (meta["schema"], meta["layout"], meta["scale_layout"], meta["output_dtype"]) != (
                SCHEMA, "row_major_k_blocks16_low_nibble_first", "row_major_e4m3", "bf16"
            ):
                raise ValueError("unsupported capture schema or layout")
            return cls(
                meta["m"], meta["n"], meta["k"], arrays["a_packed"], arrays["b_packed"],
                arrays["a_scales"], arrays["b_scales"], meta["a_global"], meta["b_global"],
                arrays["reference"] if "reference" in arrays else None,
                meta["provenance"], meta["native_alpha"],
            ).validate()


def cpp_output(case, probe, tile=(16, 16, 32), timeout=300, dmi=False):
    """Run either the CPU numerical probe or the optional SystemC probe."""
    case.validate()
    command = [str(Path(probe).resolve())] + (["--dmi"] if dmi else [])
    # Stream large model operands in bounded chunks to avoid millions of
    # temporary Python scalar objects in a single list.
    with tempfile.TemporaryFile(mode="w+t") as stream:
        stream.write(" ".join(map(str, [case.m, case.n, case.k, *tile])) + "\n")
        for packed, scales, global_scale in (
            (case.a_packed, case.a_scales, case.a_global),
            (case.b_packed, case.b_scales, case.b_global),
        ):
            stream.write(f"{float(np.float32(global_scale))}\n")
            for array in (packed, scales):
                stream.write(f"{array.size}\n")
                flat = array.ravel()
                for offset in range(0, flat.size, 8192):
                    stream.write(" ".join(map(str, flat[offset:offset + 8192])) + "\n")
        stream.seek(0)
        result = subprocess.run(command, stdin=stream, text=True,
                                capture_output=True, check=True, timeout=timeout)
    return np.array(result.stdout.split(), dtype=np.uint16).reshape(case.m, case.n)


def compare(actual, expected, atol=0.125, rtol=0.02):
    if (actual.dtype != np.uint16 or expected.dtype != np.uint16 or
            actual.shape != expected.shape or not actual.size):
        raise ValueError("comparison requires matching nonempty BF16 bit arrays")
    if not np.isfinite([atol, rtol]).all() or min(atol, rtol) < 0:
        raise ValueError("tolerances must be finite and nonnegative")
    a = (actual.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    b = (expected.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite BF16 output")
    error = np.abs(a - b)
    failed = int(np.count_nonzero(error > atol + rtol * np.abs(b)))
    return dict(passed=failed == 0, elements=int(a.size), failures=failed,
                max_abs_error=float(error.max()), atol=atol, rtol=rtol,
                bitwise_equal=int(np.count_nonzero(actual == expected)))
