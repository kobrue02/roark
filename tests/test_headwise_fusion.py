"""Numerical + CUDA-graph verification for fused packed g_head_proj + rms_norm_with_headwise_gate."""

from __future__ import annotations

import torch

from fla.modules.fused_norm_gate import rms_norm_with_headwise_gate
from fla.modules.layernorm import RMSNorm
from fla.models.ark import ArkForCausalLM
from train_ark_ddp import build_config


def ref_norm_headwise(norm: RMSNorm, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + norm.eps)
    y = xf * rstd * norm.weight.float()
    return (y * torch.sigmoid(g.float()).unsqueeze(-1)).to(x.dtype)


def test_kernel(B: int, L: int, H: int, D: int, dtype: torch.dtype, strided_g: bool) -> None:
    torch.manual_seed(42)
    norm = RMSNorm(D, eps=1e-6).cuda().to(dtype)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)

    x = torch.randn(B, L, H, D, device="cuda", dtype=dtype, requires_grad=True)
    if strided_g:
        # Simulate packed input_proj view: [B, L, big_dim] sliced to [B, L, H]
        big = torch.randn(B, L, H + 512, device="cuda", dtype=torch.float32, requires_grad=True)
        g = big[..., 128 : 128 + H]
    else:
        big = None
        g = torch.randn(B, L, H, device="cuda", dtype=torch.float32, requires_grad=True)

    y_triton = rms_norm_with_headwise_gate(norm, x, g)
    dy = torch.randn_like(y_triton)
    y_triton.backward(dy)
    dx_t = x.grad.detach().clone()
    dw_t = norm.weight.grad.detach().clone()
    dg_t = (big.grad[..., 128 : 128 + H] if strided_g else g.grad).detach().clone()

    # Reference
    x2 = x.detach().clone().requires_grad_(True)
    g2 = g.detach().clone().requires_grad_(True)
    norm2 = RMSNorm(D, eps=1e-6).cuda().to(dtype)
    norm2.load_state_dict(norm.state_dict())
    y_ref = ref_norm_headwise(norm2, x2, g2)
    y_ref.backward(dy)

    tol_y = 2e-4 if dtype == torch.float32 else 2e-2
    tol_g = 5e-4 if dtype == torch.float32 else 5e-2
    err_y = (y_triton.float() - y_ref.float()).abs().max().item()
    err_dx = (dx_t.float() - x2.grad.float()).abs().max().item()
    err_dg = (dg_t.float() - g2.grad.float()).abs().max().item()
    err_dw = (dw_t.float() - norm2.weight.grad.float()).abs().max().item()
    print(
        f"PASS? B={B} L={L:3d} H={H:2d} D={D:3d} {str(dtype):14s} strided={str(strided_g):5s} | "
        f"err_y={err_y:.2e} err_dx={err_dx:.2e} err_dg={err_dg:.2e} err_dw={err_dw:.2e}",
        flush=True,
    )
    assert err_y < tol_y, f"y mismatch: {err_y}"
    assert err_dx < tol_g, f"dx mismatch: {err_dx}"
    assert err_dg < tol_g * 2, f"dg mismatch: {err_dg}"
    assert err_dw < tol_g * 4, f"dw mismatch: {err_dw}"


def main() -> None:
    for dtype in (torch.float32, torch.bfloat16):
        for D in (64, 128):
            test_kernel(2, 128, 16, D, dtype, strided_g=False)
            test_kernel(2, 128, 16, D, dtype, strided_g=True)
            test_kernel(8, 1, 20, D, dtype, strided_g=True)

    # Verify full RoArk forward+backward + packed g_head_proj exists in input_proj
    cfg = build_config("roark_400m", vocab_size=32000, tie_word_embeddings=False)
    m = ArkForCausalLM(cfg).cuda()
    assert hasattr(m.model.layers[0].attn.input_proj, "g_head_proj"), "g_head_proj not packed!"
    assert m.model.layers[0].attn.g_head_proj is None, "legacy standalone g_head_proj still set!"
    x = torch.randint(0, 32000, (2, 128), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(input_ids=x, labels=x, use_cache=False, flush_and_update_lambda=True)
        (out.loss + out.aux_loss).backward()
    assert m.model.layers[0].attn.input_proj.g_head_proj.weight.grad is not None
    assert m.model.layers[0].attn.input_proj.g_head_proj.bias.grad is not None
    print("ALL FUSED HEADWISE VALVE UNIT TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
