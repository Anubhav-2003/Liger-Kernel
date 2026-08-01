import torch
import torch.nn as nn

from liger_kernel.ops import LigerDualGemmSwiGLUFunction


class LigerDualGemmSwiGLU(nn.Module):
    """Bias-free gate/up projections with a recomputing backward pass."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        gate_multiplier: float = 1.0,
        bias: bool = False,
    ):
        super().__init__()
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError(
                f"hidden_size and intermediate_size must be positive, got {hidden_size} and {intermediate_size}"
            )
        if bias:
            raise NotImplementedError("LigerDualGemmSwiGLU does not support projection bias")

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_multiplier = float(gate_multiplier)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return LigerDualGemmSwiGLUFunction.apply(
            x,
            self.gate_proj.weight,
            self.up_proj.weight,
            self.gate_multiplier,
        )

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, "
            f"gate_multiplier={self.gate_multiplier}, bias=False"
        )
