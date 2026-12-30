"""Compare a saved case against the C++ functional simulator or native CUDA."""

import argparse
import json

import numpy as np

from .case import GemmCase, compare, cpp_output, round_up
from .native import NativeUnavailable, run_native


def synthetic(m, n, k, seed):
    rng = np.random.default_rng(seed)
    blocks = round_up(k, 16) // 16
    # Moderate scales keep the synthetic workload in a useful numerical range.
    return GemmCase(m, n, k, rng.integers(0, 256, (m, blocks * 8), dtype=np.uint8),
                    rng.integers(0, 256, (n, blocks * 8), dtype=np.uint8),
                    rng.integers(40, 57, (m, blocks), dtype=np.uint8),
                    rng.integers(40, 57, (n, blocks), dtype=np.uint8),
                    0.5, 0.25, provenance={"kind": "synthetic", "seed": seed}).validate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case")
    source.add_argument("--synthetic", nargs=3, type=int, metavar=("M", "N", "K"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--dmi", action="store_true", help="enable DMI in the SoC probe")
    parser.add_argument("--tile", type=int, nargs=3, default=(16, 16, 32))
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--atol", type=float, default=0.125)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--save")
    args = parser.parse_args()
    try:
        case = GemmCase.load(args.case) if args.case else synthetic(*args.synthetic, args.seed)
        actual = cpp_output(case, args.probe, tile=args.tile, timeout=args.timeout, dmi=args.dmi)
        report = {"shape": [case.m, case.n, case.k], "probe": args.probe}
        passed = True
        if case.reference is not None:
            report["saved_reference"] = compare(actual, case.reference, args.atol, args.rtol)
            passed &= report["saved_reference"]["passed"]
        if args.native:
            native, timing = run_native(case, args.device, args.warmup, args.iterations)
            report["native"] = timing
            report["native_comparison"] = compare(actual, native, args.atol, args.rtol)
            passed &= report["native_comparison"]["passed"]
            if case.reference is None:
                case.reference = native
                case.provenance["reference"] = timing
        elif case.reference is None:
            report["status"] = "functional_only_no_reference"
            case.reference = actual
            case.provenance["reference"] = "cpp_functional_simulation"
        if args.save:
            case.save(args.save)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if passed else 1
    except NativeUnavailable as error:
        print(json.dumps({"status": "native_unavailable", "reason": str(error)}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
