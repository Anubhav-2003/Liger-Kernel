from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from test.utils import assert_verbose_allclose
from test.utils import set_seed
from test.utils import supports_bfloat16

import liger_kernel.transformers.swiglu as swiglu

from liger_kernel.ops import LigerDualGemmSwiGLUFunction
from liger_kernel.transformers.dual_gemm_swiglu import LigerDualGemmSwiGLU
from liger_kernel.transformers.functional import liger_dual_gemm_swiglu
from liger_kernel.transformers.swiglu import LigerFalconH1SwiGLUMLP
from liger_kernel.transformers.swiglu import LigerSwiGLUMLP
from liger_kernel.utils import infer_device


class TorchDualGemmSwiGLU(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        gate_multiplier: float = 1.0,
    ):
        super().__init__()
        self.gate_multiplier = float(gate_multiplier)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.linear(x, self.gate_proj.weight)
        up = F.linear(x, self.up_proj.weight)
        return F.silu(gate * self.gate_multiplier) * up


set_seed(42)
device = infer_device()
torch.set_float32_matmul_precision("high")
pytestmark = pytest.mark.skipif(
    device != "cuda" or torch.version.hip is not None,
    reason="dual GEMM SwiGLU requires an NVIDIA GPU",
)


def test_swiglu_mlp_uses_dual_gemm_for_inference(monkeypatch):
    config = SimpleNamespace(hidden_size=64, intermediate_size=96, hidden_act="silu")
    layer = LigerSwiGLUMLP(config).to(device)
    x = torch.randn(2, 256, config.hidden_size, device=device)

    calls = 0
    dual_gemm_forward = swiglu.dual_gemm_swiglu_forward

    def traced_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return dual_gemm_forward(*args, **kwargs)

    monkeypatch.setattr(swiglu, "dual_gemm_swiglu_forward", traced_forward)
    with torch.no_grad():
        expected = layer.down_proj(F.silu(layer.gate_proj(x)) * layer.up_proj(x))
        actual = layer(x)

    assert calls == 1
    assert_verbose_allclose(actual, expected, atol=5e-3, rtol=2e-2)


def test_swiglu_mlp_keeps_existing_path_for_small_inference(monkeypatch):
    config = SimpleNamespace(hidden_size=64, intermediate_size=96, hidden_act="silu")
    layer = LigerSwiGLUMLP(config).to(device)
    x = torch.randn(16, config.hidden_size, device=device)

    monkeypatch.setattr(
        swiglu,
        "dual_gemm_swiglu_forward",
        lambda *args, **kwargs: pytest.fail("dual GEMM used below its crossover point"),
    )
    with torch.no_grad():
        layer(x)


def test_swiglu_mlp_keeps_existing_training_path(monkeypatch):
    config = SimpleNamespace(hidden_size=64, intermediate_size=96, hidden_act="silu")
    layer = LigerSwiGLUMLP(config).to(device)
    x = torch.randn(2, 7, config.hidden_size, device=device, requires_grad=True)

    monkeypatch.setattr(
        swiglu,
        "dual_gemm_swiglu_forward",
        lambda *args, **kwargs: pytest.fail("inference-only dual GEMM used while gradients were enabled"),
    )
    layer(x).sum().backward()
    assert x.grad is not None


def test_falcon_h1_mlp_uses_dual_gemm_with_multipliers(monkeypatch):
    config = SimpleNamespace(
        hidden_size=64,
        intermediate_size=96,
        hidden_act="silu",
        mlp_bias=False,
        mlp_multipliers=(0.5, 2.0),
    )
    layer = LigerFalconH1SwiGLUMLP(config).to(device)
    x = torch.randn(2, 256, config.hidden_size, device=device)

    calls = 0
    dual_gemm_forward = swiglu.dual_gemm_swiglu_forward

    def traced_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return dual_gemm_forward(*args, **kwargs)

    monkeypatch.setattr(swiglu, "dual_gemm_swiglu_forward", traced_forward)
    with torch.no_grad():
        hidden_states = F.silu(layer.gate_proj(x) * layer.gate_multiplier) * layer.up_proj(x)
        expected = layer.down_proj(hidden_states * layer.down_multiplier)
        actual = layer(x)

    assert calls == 1
    assert_verbose_allclose(actual, expected, atol=5e-3, rtol=2e-2)


@pytest.mark.parametrize(
    "batch_size,seq_len,hidden_size,intermediate_size",
    [
        (1, 1, 32, 32),
        (2, 7, 64, 96),
        (1, 65, 123, 77),
    ],
)
@pytest.mark.parametrize("gate_multiplier", [0.5, 1.0, 2.0])
@pytest.mark.parametrize(
    "dtype,atol,rtol,grad_atol",
    [
        # Triton and cuBLAS use TF32 tensor cores but reduce partial sums in a
        # different order. Weight gradients amplify the resulting near-zero
        # differences across the token dimension.
        (torch.float32, 5e-3, 2e-2, 1e-2),
        (torch.float16, 2e-2, 5e-2, 2e-2),
        pytest.param(
            torch.bfloat16,
            1e-1,
            8e-2,
            1e-1,
            marks=pytest.mark.skipif(not supports_bfloat16(), reason="bfloat16 not supported on this GPU"),
        ),
    ],
)
def test_dual_gemm_swiglu_forward_backward(
    batch_size,
    seq_len,
    hidden_size,
    intermediate_size,
    gate_multiplier,
    dtype,
    atol,
    rtol,
    grad_atol,
):
    x = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)
    x_torch = x.clone().requires_grad_(True)
    x_liger = x.clone().requires_grad_(True)

    torch_layer = TorchDualGemmSwiGLU(hidden_size, intermediate_size, gate_multiplier).to(device).to(dtype)
    liger_layer = LigerDualGemmSwiGLU(hidden_size, intermediate_size, gate_multiplier).to(device).to(dtype)
    liger_layer.gate_proj.weight.data.copy_(torch_layer.gate_proj.weight.data)
    liger_layer.up_proj.weight.data.copy_(torch_layer.up_proj.weight.data)

    output_torch = torch_layer(x_torch)
    output_liger = liger_layer(x_liger)
    assert_verbose_allclose(output_liger, output_torch, atol=atol, rtol=rtol, extra_info="[output]")

    grad_output = torch.randn_like(output_torch)
    output_torch.backward(grad_output)
    output_liger.backward(grad_output)
    assert_verbose_allclose(x_liger.grad, x_torch.grad, atol=atol, rtol=rtol, extra_info="[x.grad]")
    assert_verbose_allclose(
        liger_layer.gate_proj.weight.grad,
        torch_layer.gate_proj.weight.grad,
        atol=grad_atol,
        rtol=rtol,
        extra_info="[gate_weight.grad]",
    )
    assert_verbose_allclose(
        liger_layer.up_proj.weight.grad,
        torch_layer.up_proj.weight.grad,
        atol=grad_atol,
        rtol=rtol,
        extra_info="[up_weight.grad]",
    )


@pytest.mark.parametrize("shape", [(3, 5, 64), (17, 123)])
def test_dual_gemm_swiglu_functional_matches_function(shape):
    hidden_size = shape[-1]
    intermediate_size = 79
    x = torch.randn(*shape, device=device)
    gate_weight = torch.randn(intermediate_size, hidden_size, device=device) * 0.02
    up_weight = torch.randn(intermediate_size, hidden_size, device=device) * 0.02

    x_functional = x.clone().requires_grad_(True)
    x_function = x.clone().requires_grad_(True)
    gate_functional = gate_weight.clone().requires_grad_(True)
    gate_function = gate_weight.clone().requires_grad_(True)
    up_functional = up_weight.clone().requires_grad_(True)
    up_function = up_weight.clone().requires_grad_(True)

    output_functional = liger_dual_gemm_swiglu(x_functional, gate_functional, up_functional, 0.5)
    output_function = LigerDualGemmSwiGLUFunction.apply(x_function, gate_function, up_function, 0.5)
    assert_verbose_allclose(output_functional, output_function, atol=0.0, rtol=0.0)

    grad_output = torch.randn_like(output_functional)
    output_functional.backward(grad_output)
    output_function.backward(grad_output)
    assert_verbose_allclose(x_functional.grad, x_function.grad, atol=0.0, rtol=0.0)
    assert_verbose_allclose(gate_functional.grad, gate_function.grad, atol=0.0, rtol=0.0)
    assert_verbose_allclose(up_functional.grad, up_function.grad, atol=0.0, rtol=0.0)


def test_dual_gemm_swiglu_handles_noncontiguous_inputs():
    x = torch.randn(2, 7, 128, device=device)[:, :, ::2]
    gate_weight = (torch.randn(96, 128, device=device) * 0.02)[:, ::2]
    up_weight = (torch.randn(96, 128, device=device) * 0.02)[:, ::2]
    assert not x.is_contiguous()
    assert not gate_weight.is_contiguous()
    assert not up_weight.is_contiguous()

    expected = F.silu(F.linear(x, gate_weight)) * F.linear(x, up_weight)
    actual = liger_dual_gemm_swiglu(x, gate_weight, up_weight)
    assert actual.shape == (2, 7, 96)
    assert_verbose_allclose(actual, expected, atol=5e-3, rtol=2e-2)


def test_dual_gemm_swiglu_empty_batch_backward():
    x = torch.empty(2, 0, 32, device=device, requires_grad=True)
    gate_weight = torch.randn(48, 32, device=device, requires_grad=True)
    up_weight = torch.randn(48, 32, device=device, requires_grad=True)

    output = liger_dual_gemm_swiglu(x, gate_weight, up_weight)
    assert output.shape == (2, 0, 48)
    output.sum().backward()
    assert torch.count_nonzero(x.grad) == 0
    assert torch.count_nonzero(gate_weight.grad) == 0
    assert torch.count_nonzero(up_weight.grad) == 0


def test_dual_gemm_swiglu_optimizer_step_matches_torch():
    hidden_size = 64
    intermediate_size = 96
    x = torch.randn(2, 7, hidden_size, device=device)
    target = torch.randn(2, 7, intermediate_size, device=device)

    torch_layer = TorchDualGemmSwiGLU(hidden_size, intermediate_size).to(device)
    liger_layer = LigerDualGemmSwiGLU(hidden_size, intermediate_size).to(device)
    liger_layer.load_state_dict(torch_layer.state_dict())
    torch_optimizer = torch.optim.SGD(torch_layer.parameters(), lr=1e-3)
    liger_optimizer = torch.optim.SGD(liger_layer.parameters(), lr=1e-3)

    torch_loss = F.mse_loss(torch_layer(x), target)
    liger_loss = F.mse_loss(liger_layer(x), target)
    torch_loss.backward()
    liger_loss.backward()
    torch_optimizer.step()
    liger_optimizer.step()

    assert_verbose_allclose(liger_loss, torch_loss, atol=5e-3, rtol=2e-2)
    assert_verbose_allclose(
        liger_layer.gate_proj.weight,
        torch_layer.gate_proj.weight,
        atol=1e-4,
        rtol=1e-3,
        extra_info="[gate_weight after optimizer step]",
    )
    assert_verbose_allclose(
        liger_layer.up_proj.weight,
        torch_layer.up_proj.weight,
        atol=1e-4,
        rtol=1e-3,
        extra_info="[up_weight after optimizer step]",
    )


def test_dual_gemm_swiglu_rejects_invalid_inputs():
    x = torch.randn(4, 32, device=device)
    gate_weight = torch.randn(48, 32, device=device)
    up_weight = torch.randn(49, 32, device=device)

    with pytest.raises(ValueError, match="identical shapes"):
        liger_dual_gemm_swiglu(x, gate_weight, up_weight)

    wrong_hidden_gate_weight = torch.randn(48, 31, device=device)
    wrong_hidden_up_weight = torch.randn_like(wrong_hidden_gate_weight)
    with pytest.raises(ValueError, match="weight hidden size"):
        liger_dual_gemm_swiglu(x, wrong_hidden_gate_weight, wrong_hidden_up_weight)


def test_dual_gemm_swiglu_module_rejects_bias():
    with pytest.raises(NotImplementedError, match="does not support projection bias"):
        LigerDualGemmSwiGLU(32, 64, bias=True)
