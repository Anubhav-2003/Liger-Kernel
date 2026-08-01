import torch
import triton
import triton.language as tl

from liger_kernel.ops.utils import ensure_contiguous


def _get_dual_gemm_autotune_configs():
    """Return a deliberately small search space for the register-heavy dual GEMM."""
    return [
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 16, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 64, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32, "BLOCK_K": 64, "GROUP_SIZE_M": 4}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 2}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 4}, num_warps=8, num_stages=3),
    ]


@triton.autotune(
    configs=_get_dual_gemm_autotune_configs(),
    key=["M", "N", "K"],
)
@triton.jit
def _dual_gemm_swiglu_forward_kernel(
    output_ptr,
    x_ptr,
    gate_weight_ptr,
    up_weight_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_output_m,
    stride_output_n: tl.constexpr,
    stride_x_m,
    stride_x_k: tl.constexpr,
    stride_gate_n,
    stride_gate_k: tl.constexpr,
    stride_up_n,
    stride_up_k: tl.constexpr,
    gate_multiplier,
    GROUP_SIZE_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Compute SiLU(gate_multiplier * (X @ Wg.T)) * (X @ Wu.T)."""
    pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    m_mask = m_offsets < M
    n_mask = n_offsets < N

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        k_indices = k_start + k_offsets
        k_mask = k_indices < K

        x_ptrs = x_ptr + m_offsets[:, None] * stride_x_m + k_indices[None, :] * stride_x_k
        x_tile = tl.load(
            x_ptrs,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        gate_ptrs = gate_weight_ptr + n_offsets[:, None] * stride_gate_n + k_indices[None, :] * stride_gate_k
        gate_tile = tl.load(
            gate_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc_gate = tl.dot(x_tile, tl.trans(gate_tile), acc=acc_gate)

        up_ptrs = up_weight_ptr + n_offsets[:, None] * stride_up_n + k_indices[None, :] * stride_up_k
        up_tile = tl.load(
            up_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc_up = tl.dot(x_tile, tl.trans(up_tile), acc=acc_up)

    # Match the transformer expression's dtype boundaries: each linear output
    # is rounded to the output dtype before the activation and multiplication.
    output_dtype: tl.constexpr = output_ptr.dtype.element_ty
    gate = acc_gate.to(output_dtype).to(tl.float32)
    up = acc_up.to(output_dtype).to(tl.float32)
    scaled_gate = gate * gate_multiplier
    silu_gate = scaled_gate * tl.sigmoid(scaled_gate)
    silu_gate = silu_gate.to(output_dtype).to(tl.float32)
    result = silu_gate * up

    output_ptrs = output_ptr + m_offsets[:, None] * stride_output_m + n_offsets[None, :] * stride_output_n
    tl.store(output_ptrs, result, mask=m_mask[:, None] & n_mask[None, :])


@triton.autotune(
    configs=_get_dual_gemm_autotune_configs(),
    key=["M", "N", "K"],
)
@triton.jit
def _dual_gemm_swiglu_backward_prep_kernel(
    d_gate_ptr,
    d_up_ptr,
    grad_output_ptr,
    x_ptr,
    gate_weight_ptr,
    up_weight_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_d_gate_m,
    stride_d_gate_n: tl.constexpr,
    stride_d_up_m,
    stride_d_up_n: tl.constexpr,
    stride_grad_m,
    stride_grad_n: tl.constexpr,
    stride_x_m,
    stride_x_k: tl.constexpr,
    stride_gate_n,
    stride_gate_k: tl.constexpr,
    stride_up_n,
    stride_up_k: tl.constexpr,
    gate_multiplier,
    GROUP_SIZE_M: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Recompute the two projections and produce their pre-activation gradients."""
    pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % num_pid_in_group) % group_size_m
    pid_n = (pid % num_pid_in_group) // group_size_m

    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offsets = tl.arange(0, BLOCK_K)
    m_mask = m_offsets < M
    n_mask = n_offsets < N
    output_mask = m_mask[:, None] & n_mask[None, :]

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k_start in tl.range(0, K, BLOCK_K):
        k_indices = k_start + k_offsets
        k_mask = k_indices < K

        x_ptrs = x_ptr + m_offsets[:, None] * stride_x_m + k_indices[None, :] * stride_x_k
        x_tile = tl.load(
            x_ptrs,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

        gate_ptrs = gate_weight_ptr + n_offsets[:, None] * stride_gate_n + k_indices[None, :] * stride_gate_k
        gate_tile = tl.load(
            gate_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc_gate = tl.dot(x_tile, tl.trans(gate_tile), acc=acc_gate)

        up_ptrs = up_weight_ptr + n_offsets[:, None] * stride_up_n + k_indices[None, :] * stride_up_k
        up_tile = tl.load(
            up_ptrs,
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
            eviction_policy="evict_last",
        )
        acc_up = tl.dot(x_tile, tl.trans(up_tile), acc=acc_up)

    grad_ptrs = grad_output_ptr + m_offsets[:, None] * stride_grad_m + n_offsets[None, :] * stride_grad_n
    grad_output = tl.load(grad_ptrs, mask=output_mask, other=0.0).to(tl.float32)

    output_dtype: tl.constexpr = grad_output_ptr.dtype.element_ty
    gate = acc_gate.to(output_dtype).to(tl.float32)
    up = acc_up.to(output_dtype).to(tl.float32)
    scaled_gate = gate * gate_multiplier
    sigmoid_gate = tl.sigmoid(scaled_gate)
    silu_gate = scaled_gate * sigmoid_gate
    rounded_silu_gate = silu_gate.to(output_dtype).to(tl.float32)

    d_up = grad_output * rounded_silu_gate
    silu_derivative = sigmoid_gate + silu_gate * (1.0 - sigmoid_gate)
    d_gate = grad_output * up * silu_derivative * gate_multiplier

    d_gate_ptrs = d_gate_ptr + m_offsets[:, None] * stride_d_gate_m + n_offsets[None, :] * stride_d_gate_n
    d_up_ptrs = d_up_ptr + m_offsets[:, None] * stride_d_up_m + n_offsets[None, :] * stride_d_up_n
    tl.store(d_gate_ptrs, d_gate, mask=output_mask)
    tl.store(d_up_ptrs, d_up, mask=output_mask)


def _validate_inputs(x: torch.Tensor, gate_weight: torch.Tensor, up_weight: torch.Tensor) -> tuple[int, int, int]:
    if x.ndim < 1:
        raise ValueError(f"x must have at least one dimension, got shape {tuple(x.shape)}")
    if gate_weight.ndim != 2 or up_weight.ndim != 2:
        raise ValueError(
            "gate_weight and up_weight must both be two-dimensional; "
            f"got {tuple(gate_weight.shape)} and {tuple(up_weight.shape)}"
        )
    if gate_weight.shape != up_weight.shape:
        raise ValueError(
            "gate_weight and up_weight must have identical shapes; "
            f"got {tuple(gate_weight.shape)} and {tuple(up_weight.shape)}"
        )

    N, K = gate_weight.shape
    if x.shape[-1] != K:
        raise ValueError(f"x.shape[-1] must equal weight hidden size {K}, got {x.shape[-1]}")
    if N == 0 or K == 0:
        raise ValueError(f"weight dimensions must be non-zero, got {tuple(gate_weight.shape)}")
    if x.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        raise TypeError(f"x must use float16, bfloat16, or float32, got {x.dtype}")
    if gate_weight.dtype != x.dtype or up_weight.dtype != x.dtype:
        raise TypeError(
            "x, gate_weight, and up_weight must have the same dtype; "
            f"got {x.dtype}, {gate_weight.dtype}, and {up_weight.dtype}"
        )
    if x.device != gate_weight.device or x.device != up_weight.device:
        raise ValueError(
            "x, gate_weight, and up_weight must be on the same device; "
            f"got {x.device}, {gate_weight.device}, and {up_weight.device}"
        )
    if not x.is_cuda or torch.version.hip is not None:
        raise ValueError(f"dual_gemm_swiglu requires an NVIDIA CUDA tensor, got device {x.device}")

    M = x.numel() // K
    return M, N, K


def dual_gemm_swiglu_forward(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    gate_multiplier: float = 1.0,
) -> torch.Tensor:
    """Fused forward for ``SiLU(gate_multiplier * (x @ Wg.T)) * (x @ Wu.T)``."""
    M, N, K = _validate_inputs(x, gate_weight, up_weight)
    output_shape = (*x.shape[:-1], N)
    if M == 0:
        return torch.empty(output_shape, dtype=x.dtype, device=x.device)

    x_2d = x.reshape(M, K)
    output = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _dual_gemm_swiglu_forward_kernel[grid](
        output,
        x_2d,
        gate_weight,
        up_weight,
        M=M,
        N=N,
        K=K,
        stride_output_m=output.stride(0),
        stride_output_n=output.stride(1),
        stride_x_m=x_2d.stride(0),
        stride_x_k=x_2d.stride(1),
        stride_gate_n=gate_weight.stride(0),
        stride_gate_k=gate_weight.stride(1),
        stride_up_n=up_weight.stride(0),
        stride_up_k=up_weight.stride(1),
        gate_multiplier=float(gate_multiplier),
    )
    return output.view(output_shape)


def dual_gemm_swiglu_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    gate_multiplier: float = 1.0,
    needs_input_grad: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Memory-efficient backward that recomputes gate/up instead of saving them."""
    M, N, K = _validate_inputs(x, gate_weight, up_weight)
    expected_shape = (*x.shape[:-1], N)
    if grad_output.shape != expected_shape:
        raise ValueError(f"grad_output must have shape {expected_shape}, got {tuple(grad_output.shape)}")
    if grad_output.dtype != x.dtype or grad_output.device != x.device:
        raise ValueError(
            f"grad_output must match x dtype/device ({x.dtype}, {x.device}), "
            f"got ({grad_output.dtype}, {grad_output.device})"
        )
    if not any(needs_input_grad):
        return None, None, None
    if M == 0:
        d_x = torch.zeros_like(x) if needs_input_grad[0] else None
        d_gate_weight = torch.zeros_like(gate_weight) if needs_input_grad[1] else None
        d_up_weight = torch.zeros_like(up_weight) if needs_input_grad[2] else None
        return d_x, d_gate_weight, d_up_weight

    x_2d = x.reshape(M, K)
    grad_output_2d = grad_output.reshape(M, N)
    d_gate = torch.empty_like(grad_output_2d)
    d_up = torch.empty_like(grad_output_2d)
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    _dual_gemm_swiglu_backward_prep_kernel[grid](
        d_gate,
        d_up,
        grad_output_2d,
        x_2d,
        gate_weight,
        up_weight,
        M=M,
        N=N,
        K=K,
        stride_d_gate_m=d_gate.stride(0),
        stride_d_gate_n=d_gate.stride(1),
        stride_d_up_m=d_up.stride(0),
        stride_d_up_n=d_up.stride(1),
        stride_grad_m=grad_output_2d.stride(0),
        stride_grad_n=grad_output_2d.stride(1),
        stride_x_m=x_2d.stride(0),
        stride_x_k=x_2d.stride(1),
        stride_gate_n=gate_weight.stride(0),
        stride_gate_k=gate_weight.stride(1),
        stride_up_n=up_weight.stride(0),
        stride_up_k=up_weight.stride(1),
        gate_multiplier=float(gate_multiplier),
    )

    d_x = None
    if needs_input_grad[0]:
        d_x_2d = torch.mm(d_gate, gate_weight)
        d_x_2d.addmm_(d_up, up_weight)
        d_x = d_x_2d.view_as(x)
    d_gate_weight = torch.mm(d_gate.t(), x_2d) if needs_input_grad[1] else None
    d_up_weight = torch.mm(d_up.t(), x_2d) if needs_input_grad[2] else None
    return d_x, d_gate_weight, d_up_weight


class LigerDualGemmSwiGLUFunction(torch.autograd.Function):
    """Autograd function for fused dual-GEMM SwiGLU with recomputation in backward."""

    @staticmethod
    @ensure_contiguous
    def forward(
        ctx,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        up_weight: torch.Tensor,
        gate_multiplier: float = 1.0,
    ) -> torch.Tensor:
        output = dual_gemm_swiglu_forward(x, gate_weight, up_weight, gate_multiplier)
        ctx.save_for_backward(x, gate_weight, up_weight)
        ctx.gate_multiplier = float(gate_multiplier)
        return output

    @staticmethod
    @ensure_contiguous
    def backward(ctx, grad_output: torch.Tensor):
        x, gate_weight, up_weight = ctx.saved_tensors
        d_x, d_gate_weight, d_up_weight = dual_gemm_swiglu_backward(
            grad_output,
            x,
            gate_weight,
            up_weight,
            ctx.gate_multiplier,
            ctx.needs_input_grad[:3],
        )
        return d_x, d_gate_weight, d_up_weight, None


def dual_gemm_swiglu(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    gate_multiplier: float = 1.0,
) -> torch.Tensor:
    """Apply the autograd-enabled fused dual-GEMM SwiGLU operation."""
    return LigerDualGemmSwiGLUFunction.apply(x, gate_weight, up_weight, gate_multiplier)
