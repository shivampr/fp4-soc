"""Capture one actual BF16 NVFP4 CUTLASS GEMM from a pinned Qwen checkpoint."""

import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .case import GemmCase
from .layout import unswizzle
from .native import NativeUnavailable, VLLM_VERSION, require_native

MODEL = "RedHatAI/Qwen3-8B-NVFP4"
REVISION = "ade3d72649aee1467cd1f0cd374c72f0960b0832"


def canonical_capture(a, b, a_scales, b_scales, a_quant, b_quant, alpha, output,
                      provenance):
    m, n, k = a.shape[0], b.shape[0], a.shape[1] * 2
    if k % 16 or b.shape[1] * 2 != k:
        raise ValueError("capture requires equal block-aligned reduction dimensions")
    for scale in (a_quant, b_quant):
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("invalid source quantization multiplier")
    return GemmCase(
        m, n, k, a, b, unswizzle(a_scales, m, k // 16),
        unswizzle(b_scales, n, k // 16),
        float(np.float32(1 / a_quant)), float(np.float32(1 / b_quant)),
        output, provenance, alpha,
    ).validate()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="private NPZ capture file")
    parser.add_argument("--layer", default="model.layers.0.mlp.down_proj")
    parser.add_argument("--prompt", default="Explain matrix multiplication briefly.")
    parser.add_argument("--max-model-len", type=int, default=512)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    if output.exists():
        parser.error("capture output already exists")
    # Configure before importing torch/vLLM or initializing the engine.
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VLLM_NVFP4_GEMM_BACKEND"] = "cutlass"
    os.environ["VLLM_USE_NVFP4_CT_EMULATIONS"] = "0"
    try:
        torch, _, _, capability = require_native("cuda:0")
    except NativeUnavailable as error:
        print(f"Native capture unavailable: {error}")
        return 2
    from vllm import LLM, SamplingParams
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w4a4_nvfp4 as scheme,
    )

    llm = LLM(model=MODEL, revision=REVISION, dtype="bfloat16",
              tensor_parallel_size=1, enforce_eager=True, max_model_len=args.max_model_len,
              trust_remote_code=False)
    original_apply = scheme.CompressedTensorsW4A4Fp4.apply_weights
    original_mm = scheme.cutlass_scaled_fp4_mm
    captured = False

    def apply(self, layer, x, bias=None):
        nonlocal captured
        if captured or getattr(layer, "prefix", None) != args.layer:
            return original_apply(self, layer, x, bias)
        if self.backend != "cutlass":
            raise RuntimeError("selected layer is not using the native CUTLASS backend")

        def capture_mm(a, b, sa, sb, alpha, dtype):
            nonlocal captured
            if dtype != torch.bfloat16:
                raise RuntimeError("capture requires BF16 output")
            result = original_mm(a, b, sa, sb, alpha, dtype)

            def raw(tensor):
                return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().copy()

            case = canonical_capture(
                raw(a), raw(b), raw(sa), raw(sb),
                layer.input_global_scale.item(), layer.weight_global_scale.item(),
                alpha.item(),
                result.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16).copy(),
                dict(kind="native_vllm_capture", model=MODEL, revision=REVISION,
                     license="Apache-2.0", layer=args.layer, vllm=VLLM_VERSION,
                     torch=torch.__version__, cuda=torch.version.cuda,
                     capability=list(capability), backend="cutlass", bias_included=False,
                     source_scale_layout="cutlass_128x4_interleaved",
                     input_quant_multiplier=layer.input_global_scale.item(),
                     weight_quant_multiplier=layer.weight_global_scale.item()),
            )
            case.save(output)
            captured = True
            return result

        # The original layer executes its actual quantization and GEMM. Capture
        # the native operator arguments and result before the optional bias.
        with patch.object(scheme, "cutlass_scaled_fp4_mm", capture_mm):
            return original_apply(self, layer, x, bias)

    # Install only for generation, after profiling/warmup during initialization.
    with patch.object(scheme.CompressedTensorsW4A4Fp4, "apply_weights", apply):
        llm.generate([args.prompt], SamplingParams(max_tokens=1, temperature=0))
    if not captured:
        raise RuntimeError("selected NVFP4 layer was not captured; check its prefix and engine mode")
    print(f"Saved one private capture to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
