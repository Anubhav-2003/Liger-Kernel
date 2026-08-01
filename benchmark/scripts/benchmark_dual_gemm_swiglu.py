import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_model_configs import MODEL_REGISTRY
from benchmark_model_configs import build_model_config_sweep
from benchmark_model_configs import build_token_length_sweep
from benchmark_model_configs import get_benchmark_model_config
from utils import SingleBenchmarkRunInput
from utils import build_memory_bench_fn
from utils import build_speed_bench_fn
from utils import parse_benchmark_script_args
from utils import run_benchmarks

from liger_kernel.ops import LigerSiLUMulFunction
from liger_kernel.transformers.dual_gemm_swiglu import LigerDualGemmSwiGLU
from liger_kernel.utils import infer_device

device = infer_device()


class TorchDualGemmSwiGLU(nn.Module):
    """Unfused PyTorch reference with the same parameter layout as Liger."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.gate_proj(x)) * self.up_proj(x)


class LigerSwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x))


def setup_dual_gemm_swiglu(input: SingleBenchmarkRunInput):
    """Create an input tensor and the gate/up SwiGLU projection module."""
    cfg = input.extra_benchmark_config
    if isinstance(input.x, str):
        model_cfg = MODEL_REGISTRY[input.x]
        seq_len = cfg["seq_len"]
        hidden_size = model_cfg.hidden_size
        intermediate_size = model_cfg.intermediate_size
        dtype = model_cfg.dtype
    else:
        seq_len = input.x
        hidden_size = cfg["hidden_size"]
        intermediate_size = cfg["intermediate_size"]
        dtype = cfg["dtype"]

    x = torch.randn(
        cfg["bsz"],
        seq_len,
        hidden_size,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    if input.kernel_provider == "dual_gemm":
        layer = LigerDualGemmSwiGLU(hidden_size, intermediate_size).to(device).to(dtype)
    elif input.kernel_provider == "liger":
        layer = LigerSwiGLU(hidden_size, intermediate_size).to(device).to(dtype)
    elif input.kernel_provider == "huggingface":
        layer = TorchDualGemmSwiGLU(hidden_size, intermediate_size).to(device).to(dtype)
    else:
        raise ValueError(f"Invalid provider: {input.kernel_provider} for dual_gemm_swiglu")
    return x, layer


if __name__ == "__main__":
    args = parse_benchmark_script_args()

    if args.sweep_mode == "model_config":
        common_configs = build_model_config_sweep(
            kernel_name="dual_gemm_swiglu",
            setup_fn=setup_dual_gemm_swiglu,
            model_keys=["hidden_size", "intermediate_size", "dtype"],
            probe_provider="huggingface",
            extra_configs={"bsz": 1},
            probe_dim="T",
            bt=args.bt,
            overwrite=args.overwrite,
        )
    else:
        model = get_benchmark_model_config(args.model)
        common_configs = build_token_length_sweep(
            kernel_name="dual_gemm_swiglu",
            probe_x=1024,
            model=model,
            setup_fn=setup_dual_gemm_swiglu,
            model_keys=["hidden_size", "intermediate_size", "dtype"],
            extra_configs={"bsz": 1},
            scale_dim="T",
            x_label="total tokens",
            probe_provider="huggingface",
            overwrite=args.overwrite,
        )

    common_configs["kernel_providers"] = ["huggingface", "liger", "dual_gemm"]
    run_benchmarks(
        bench_test_fn=build_speed_bench_fn(setup_dual_gemm_swiglu),
        kernel_operation_modes=["forward", "backward", "full"],
        metric_name="speed",
        metric_unit="ms",
        **common_configs,
    )
    run_benchmarks(
        bench_test_fn=build_memory_bench_fn(setup_dual_gemm_swiglu),
        kernel_operation_modes=["forward", "backward", "full"],
        metric_name="memory",
        metric_unit="MB",
        **common_configs,
    )
