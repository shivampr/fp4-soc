"""Native CUDA/CUTLASS validation through the pinned vLLM custom operation."""

import importlib.metadata

import numpy as np

from .case import round_up
from .layout import align_operand

VLLM_VERSION = "0.13.0"


class NativeUnavailable(RuntimeError):
    pass


def require_native(device):
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise NativeUnavailable(f"vLLM {VLLM_VERSION} is not installed") from exc
    if version != VLLM_VERSION:
        raise NativeUnavailable(f"expected vLLM {VLLM_VERSION}, found {version}")
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise NativeUnavailable(f"PyTorch import failed: {exc}") from exc
    if torch.__version__.split("+")[0] != "2.9.0":
        raise NativeUnavailable(f"expected PyTorch 2.9.0, found {torch.__version__}")
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise NativeUnavailable("native NVIDIA CUDA device unavailable")
    device = torch.device(device)
    if device.type != "cuda":
        raise NativeUnavailable("native adapter requires a CUDA device")
    torch.cuda.set_device(device)
    capability = torch.cuda.get_device_capability(device)
    if capability not in ((10, 0), (12, 0)):
        raise NativeUnavailable(f"unsupported compute capability {capability}; require SM100 or SM120")
    try:
        from vllm import _custom_ops as ops
    except (ImportError, OSError) as exc:
        raise NativeUnavailable(f"vLLM CUDA extension import failed: {exc}") from exc
    if not ops.cutlass_scaled_mm_supports_fp4(capability[0] * 10 + capability[1]):
        raise NativeUnavailable("vLLM reports CUTLASS FP4 unavailable")
    return torch, ops, device, capability


def run_native(case, device="cuda:0", warmup=3, iterations=20):
    case.validate()
    if warmup < 0 or iterations <= 0:
        raise ValueError("invalid iteration count")
    torch, ops, device, capability = require_native(device)
    k = round_up(case.k, 32)
    n = round_up(case.n, 32)
    a, sa = align_operand(case.a_packed, case.a_scales, case.k, case.m, k)
    b, sb = align_operand(case.b_packed, case.b_scales, case.k, n, k)
    alpha = case.native_alpha
    if alpha is None:
        alpha = np.float32(case.a_global) * np.float32(case.b_global)
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("native alpha must be positive finite FP32")
    with torch.inference_mode():
        a, b, sa, sb = [torch.from_numpy(value).to(device) for value in (a, b, sa, sb)]
        sa, sb = sa.view(torch.float8_e4m3fn), sb.view(torch.float8_e4m3fn)
        alpha = torch.tensor(float(alpha), dtype=torch.float32, device=device)

        def gemm():
            # This operator dispatches the compiled SM100/SM120 CUTLASS kernel.
            return ops.cutlass_scaled_fp4_mm(a, b, sa, sb, alpha, torch.bfloat16)

        for _ in range(warmup):
            gemm()
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            output = gemm()
        end.record()
        end.synchronize()
        elapsed_ms = start.elapsed_time(end) / iterations
        bits = output[:, :case.n].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    return bits, dict(kind="measured_native_cuda", backend="vllm_cutlass",
                      vllm=VLLM_VERSION, torch=torch.__version__, cuda=torch.version.cuda,
                      device=torch.cuda.get_device_name(device),
                      capability=list(capability), native_shape=[case.m, n, k],
                      warmup=warmup, iterations=iterations, mean_ms=elapsed_ms)
