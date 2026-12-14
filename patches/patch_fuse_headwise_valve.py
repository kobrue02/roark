"""Pack g_head_proj into Ark's Linear input_proj and fuse RMSNorm + scalar headwise sigmoid gate in Triton.

Idempotently patches:
  1. fla/modules/fused_norm_gate.py  (adds rms_norm_with_headwise_gate Triton fwd/bwd + decode kernel)
  2. fla/ops/ark/projections.py      (adds head_gate to ArkProjectionOutputs)
  3. fla/layers/ark.py               (packs g_head_proj into input_proj + calls rms_norm_with_headwise_gate)
  4. analyze_valve.py                (reads packed proj["g_head_proj"] with fallback to legacy mod.g_head_proj)
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path.home() / "ark_fla"

HEADWISE_TRITON_CODE = '''

# ---- Fused RMSNorm + Scalar Per-Head Sigmoid Valve (RoArk) ----

@triton.heuristics({
    'HAS_WEIGHT': lambda args: args['w'] is not None,
})
@triton.jit(do_not_specialize=["T"])
def rms_norm_headwise_gate_fwd_kernel(
    x,
    g,
    y,
    w,
    rstd,
    eps: tl.constexpr,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    G_HEADS: tl.constexpr,
    G_TOKEN_STRIDE: tl.constexpr,
):
    i_t = tl.program_id(0)
    o_d = tl.arange(0, BD)
    m_d = o_d < D

    p_x = tl.make_block_ptr(x, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
    b_xbar = tl.where(m_d[None, :], b_x, 0.0)
    b_var = tl.sum(b_xbar * b_xbar, axis=1) / D
    b_rstd = 1.0 / tl.sqrt(b_var + tl.full((), eps, tl.float32))

    if rstd is not None:
        p_rstd = tl.make_block_ptr(rstd, (T,), (1,), (i_t * BT,), (BT,), (0,))
        tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))

    b_y = b_x * b_rstd[:, None]
    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
        b_y = b_y * b_w[None, :]

    rows = i_t * BT + tl.arange(0, BT)
    g_off = (rows // G_HEADS).to(tl.int64) * G_TOKEN_STRIDE + (rows % G_HEADS)
    b_g = tl.load(g + g_off, mask=(rows < T), other=0.0).to(tl.float32)
    b_y = b_y * tl.sigmoid(b_g)[:, None]

    p_y = tl.make_block_ptr(y, (T, D), (D, 1), (i_t * BT, 0), (BT, BD), (1, 0))
    tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))


@triton.heuristics({
    'HAS_WEIGHT': lambda args: args['w'] is not None,
})
@triton.jit
def rms_norm_headwise_gate_fwd_kernel1(
    x,
    g,
    y,
    w,
    rstd,
    eps: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    G_HEADS: tl.constexpr,
    G_BATCH_STRIDE: tl.constexpr,
):
    i_t = tl.program_id(0)
    x += i_t * D
    y += i_t * D
    o_d = tl.arange(0, BD)
    m_d = o_d < D

    b_x = tl.load(x + o_d, mask=m_d, other=0.0).to(tl.float32)
    b_xbar = tl.where(m_d, b_x, 0.0)
    b_var = tl.sum(b_xbar * b_xbar, axis=0) / D
    b_rstd = 1.0 / tl.sqrt(b_var + tl.full((), eps, tl.float32))
    if rstd is not None:
        tl.store(rstd + i_t, b_rstd)

    b_y = b_x * b_rstd
    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
        b_y = b_y * b_w

    g_off = (i_t // G_HEADS).to(tl.int64) * G_BATCH_STRIDE + (i_t % G_HEADS)
    b_g = tl.load(g + g_off).to(tl.float32)
    b_y = b_y * tl.sigmoid(b_g)

    tl.store(y + o_d, b_y, mask=m_d)


@triton.heuristics({
    'HAS_WEIGHT': lambda args: args['w'] is not None,
})
@triton.autotune(
    configs=[
        triton.Config({'BT': BT}, num_warps=num_warps)
        for BT in [16, 32, 64]
        for num_warps in [4, 8]
    ],
    key=['D', 'NB', 'HAS_WEIGHT'],
)
@triton.jit(do_not_specialize=["T", "BS", "NB"])
def rms_norm_headwise_gate_bwd_kernel(
    x,
    g,
    w,
    dy,
    dx,
    dg,
    dw,
    rstd,
    T,
    BS,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    NB,
    HAS_WEIGHT: tl.constexpr,
):
    i_s = tl.program_id(0)
    o_d = tl.arange(0, BD)
    m_d = o_d < D
    if HAS_WEIGHT:
        b_w = tl.load(w + o_d, mask=m_d).to(tl.float32)
    if dw is not None:
        b_dw = tl.zeros((BT, BD), dtype=tl.float32)

    T_end = min(i_s * BS + BS, T)
    for i_t in range(i_s * BS, T_end, BT):
        rows = i_t + tl.arange(0, BT)
        m_t = rows < T_end

        p_x = tl.make_block_ptr(x, (T_end, D), (D, 1), (i_t, 0), (BT, BD), (1, 0))
        p_dy = tl.make_block_ptr(dy, (T_end, D), (D, 1), (i_t, 0), (BT, BD), (1, 0))
        b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
        b_dy = tl.load(p_dy, boundary_check=(0, 1)).to(tl.float32)
        b_g = tl.load(g + rows, mask=m_t, other=0.0).to(tl.float32)
        b_rstd = tl.load(rstd + rows, mask=m_t, other=0.0).to(tl.float32)

        b_xhat = tl.where(m_d[None, :], b_x * b_rstd[:, None], 0.0)
        b_y = b_xhat * b_w[None, :] if HAS_WEIGHT else b_xhat
        b_sig = tl.sigmoid(b_g)

        if dg is not None:
            b_dg = tl.sum(b_dy * b_y, axis=1) * b_sig * (1.0 - b_sig)
            tl.store(dg + rows, b_dg.to(dg.dtype.element_ty), mask=m_t)

        b_dy_gated = b_dy * b_sig[:, None]
        if dw is not None:
            b_dw += tl.where(m_t[:, None], b_dy_gated * b_xhat, 0.0)

        if dx is not None:
            b_wdy = b_dy_gated * b_w[None, :] if HAS_WEIGHT else b_dy_gated
            b_c1 = tl.sum(b_xhat * b_wdy, axis=1) / D
            b_dx = (b_wdy - b_xhat * b_c1[:, None]) * b_rstd[:, None]
            p_dx = tl.make_block_ptr(dx, (T_end, D), (D, 1), (i_t, 0), (BT, BD), (1, 0))
            tl.store(p_dx, b_dx.to(p_dx.dtype.element_ty), boundary_check=(0, 1))

    if dw is not None:
        tl.store(dw + i_s * D + o_d, tl.sum(b_dw, axis=0), mask=m_d)


def _headwise_gate_forward(x, g, w, eps, needs_grad):
    shape = x.shape
    x = x.contiguous()
    D = shape[-1]
    H = shape[-2]
    T = x.numel() // D
    y = torch.empty_like(x)
    r = torch.empty(T, device=x.device, dtype=torch.float32) if needs_grad else None
    bt = 32 if D <= 64 and T >= 4096 else 16
    nw = 4 if D <= 128 and T >= 4096 else (8 if D <= 64 else 16)
    bd = triton.next_power_of_2(D)
    if T:
        if shape[1] == 1:
            rms_norm_headwise_gate_fwd_kernel1[(T,)](
                x, g, y, w, r, eps, D, bd,
                G_HEADS=H, G_BATCH_STRIDE=g.stride(0),
                num_warps=_gated_norm_row_warps(T, D),
            )
        else:
            rms_norm_headwise_gate_fwd_kernel[(triton.cdiv(T, bt),)](
                x, g, y, w, r, eps, T, D, bt, bd,
                G_HEADS=H, G_TOKEN_STRIDE=g.stride(1),
                num_warps=nw,
            )
    return y, r


def _headwise_gate_backward(dy, x, g, w, rstd, compute_x, compute_g, compute_w):
    T, D = x.shape
    dx = torch.empty_like(x) if compute_x else None
    dg = torch.empty_like(g) if compute_g else None
    bd = triton.next_power_of_2(D)
    ns = _CONV_MP_COUNT
    bs = max(1, math.ceil(T / ns))
    dw = torch.empty((ns, D), dtype=torch.float32, device=w.device) if (w is not None and compute_w) else None
    nb = min(4, triton.cdiv(T, 2048))
    if T:
        rms_norm_headwise_gate_bwd_kernel[(ns,)](
            x=x, g=g, w=w, dy=dy, dx=dx, dg=dg, dw=dw, rstd=rstd,
            T=T, BS=bs, D=D, BD=bd, NB=nb,
        )
    dw, _ = finalize_norm_grads(dw, None, w, None)
    return dx, dg, dw


class _HeadwiseGate(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, g, w, eps):
        x_c = x.contiguous()
        y, r = _headwise_gate_forward(x_c, g, w, eps, True)
        ctx.save_for_backward(x_c.view(-1, x_c.shape[-1]), g.contiguous().view(-1), w, r)
        ctx.x_shape = x.shape
        ctx.g_shape = g.shape
        return y

    @staticmethod
    def backward(ctx, dy):
        x, g, w, r = ctx.saved_tensors
        dx, dg, dw = _headwise_gate_backward(
            dy.contiguous().view_as(x), x, g, w, r,
            compute_x=ctx.needs_input_grad[0],
            compute_g=ctx.needs_input_grad[1],
            compute_w=ctx.needs_input_grad[2],
        )
        return (
            dx.view(ctx.x_shape) if dx is not None else None,
            dg.view(ctx.g_shape) if dg is not None else None,
            dw,
            None,
        )


def rms_norm_with_headwise_gate(
    module: nn.Module,
    x: torch.Tensor,
    gate: torch.Tensor,
) -> torch.Tensor:
    """Fused RMSNorm + scalar per-head sigmoid gate reading packed projection views directly."""
    from fla.modules.layernorm import RMSNorm as _RMSNorm

    if (
        type(module) is not _RMSNorm
        or module._forward_hooks
        or module._forward_pre_hooks
        or 'forward' in module.__dict__
        or hasattr(module, 'parametrizations')
        or (module.weight is not None and not module.weight.is_contiguous())
        or x.ndim != 4
        or gate.ndim != 3
        or gate.shape != x.shape[:3]
        or gate.stride(-1) != 1
        or x.shape[-1] > 512
        or (x.shape[1] != 1 and gate.shape[0] != 1 and gate.stride(0) != gate.shape[1] * gate.stride(1))
    ):
        out = module(x)
        return out * torch.sigmoid(gate).unsqueeze(-1).to(out.dtype)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (x, gate, module.weight)
    )
    if needs_grad:
        return _HeadwiseGate.apply(x, gate, module.weight, module.eps)
    output, _ = _headwise_gate_forward(x, gate, module.weight, module.eps, False)
    return output
'''


def patch_fused_norm_gate() -> None:
    p = ROOT / "fla/modules/fused_norm_gate.py"
    txt = p.read_text()
    if "def rms_norm_with_headwise_gate(" in txt:
        print("fused_norm_gate.py already patched")
        return
    p.write_text(txt + HEADWISE_TRITON_CODE)
    print("Patched fla/modules/fused_norm_gate.py")


def patch_projections() -> None:
    p = ROOT / "fla/ops/ark/projections.py"
    txt = p.read_text()
    if "head_gate: torch.Tensor | None" in txt:
        print("projections.py already patched")
        return
    old1 = "    output_gate: torch.Tensor | None\n"
    new1 = "    output_gate: torch.Tensor | None\n    head_gate: torch.Tensor | None = None\n"
    assert old1 in txt, "output_gate field not found in projections.py"
    txt = txt.replace(old1, new1, 1)

    old2 = '    return ArkProjectionOutputs(q, k, v, q_feature, k_feature,\n                                projected["f_proj"], projected["router_proj"], projected.get("g_proj"))\n'
    new2 = (
        '    return ArkProjectionOutputs(q, k, v, q_feature, k_feature,\n'
        '                                projected["f_proj"], projected["router_proj"],\n'
        '                                projected.get("g_proj"), projected.get("g_head_proj"))\n'
    )
    assert old2 in txt, "return ArkProjectionOutputs not found in projections.py"
    txt = txt.replace(old2, new2, 1)
    p.write_text(txt)
    print("Patched fla/ops/ark/projections.py")


def patch_ark_layer() -> None:
    p = ROOT / "fla/layers/ark.py"
    txt = p.read_text()
    if "rms_norm_with_headwise_gate" in txt:
        print("ark.py already patched")
        return

    old_imp = "from fla.modules.fused_norm_gate import rms_norm_with_projected_gate"
    new_imp = "from fla.modules.fused_norm_gate import rms_norm_with_headwise_gate, rms_norm_with_projected_gate"
    assert old_imp in txt, "import not found in ark.py"
    txt = txt.replace(old_imp, new_imp, 1)

    old_proj = (
        '        if use_output_gate:\n'
        '            projections["g_proj"] = Projection(hidden_size, self.value_dim, amp_output_dtype=torch.float32)\n'
    )
    new_proj = (
        '        if use_output_gate:\n'
        '            projections["g_proj"] = Projection(hidden_size, self.value_dim, amp_output_dtype=torch.float32)\n'
        '        elif self.headwise_output_gate:\n'
        '            projections["g_head_proj"] = Projection(hidden_size, self.num_heads, bias=True, amp_output_dtype=torch.float32)\n'
    )
    assert old_proj in txt, "g_proj packing block not found in ark.py"
    txt = txt.replace(old_proj, new_proj, 1)

    old_standalone = (
        '        if self.headwise_output_gate and not self.use_output_gate:\n'
        '            self.g_head_proj = nn.Linear(hidden_size, self.num_heads, bias=True)\n'
        '        else:\n'
        '            self.g_head_proj = None\n'
    )
    new_standalone = '        self.g_head_proj = None\n'
    assert old_standalone in txt, "standalone g_head_proj block not found in ark.py"
    txt = txt.replace(old_standalone, new_standalone, 1)

    old_fwd = (
        '        if self.use_output_norm:\n'
        '            if gate is None:\n'
        '                output = self.o_norm(output, workspace=norm_workspace)\n'
        '            else:\n'
        '                output = rms_norm_with_projected_gate(self.o_norm, output, gate)\n'
        '        elif gate is not None:\n'
        '            output = output * F.silu(gate)\n'
        '\n'
        '        if self.g_head_proj is not None:\n'
        '            h_gate = torch.sigmoid(self.g_head_proj(hidden_states)).unsqueeze(-1)\n'
        '            output = output * h_gate.to(output.dtype)\n'
    )
    new_fwd = (
        '        head_gate = projected.head_gate if (self.headwise_output_gate and not self.use_output_gate) else None\n'
        '        if self.use_output_norm:\n'
        '            if gate is not None:\n'
        '                output = rms_norm_with_projected_gate(self.o_norm, output, gate)\n'
        '            elif head_gate is not None:\n'
        '                output = rms_norm_with_headwise_gate(self.o_norm, output, head_gate)\n'
        '            else:\n'
        '                output = self.o_norm(output, workspace=norm_workspace)\n'
        '        elif gate is not None:\n'
        '            output = output * F.silu(gate)\n'
        '        elif head_gate is not None:\n'
        '            output = output * torch.sigmoid(head_gate).unsqueeze(-1).to(output.dtype)\n'
    )
    assert old_fwd in txt, "forward norm+gate block not found in ark.py"
    txt = txt.replace(old_fwd, new_fwd, 1)
    p.write_text(txt)
    print("Patched fla/layers/ark.py")


def patch_analyze_valve() -> None:
    p = ROOT / "analyze_valve.py"
    txt = p.read_text()
    if '"g_head_proj" in proj' in txt:
        print("analyze_valve.py already patched")
        return
    old = '                if getattr(mod, "g_head_proj", None) is not None:\n                    g = torch.sigmoid(mod.g_head_proj(h).float())  # [B, T, H]'
    new = (
        '                if "g_head_proj" in proj:\n'
        '                    g = torch.sigmoid(proj["g_head_proj"].float())  # [B, T, H]\n'
        '                    gates[layer_idx] = g.detach().cpu()\n'
        '                elif getattr(mod, "g_head_proj", None) is not None:\n'
        '                    g = torch.sigmoid(mod.g_head_proj(h).float())  # [B, T, H]'
    )
    assert old in txt, "g_head_proj check not found in analyze_valve.py"
    txt = txt.replace(old, new, 1)
    # Remove duplicate gates[layer_idx] line on legacy branch? Wait: keep it right after old line!
    # In original: line 82 if..., line 83 g=..., line 84 gates[layer_idx]=... -> so replacing 82-83 keeps line 84 on the elif branch!
    p.write_text(txt)
    print("Patched analyze_valve.py")


def main() -> None:
    patch_fused_norm_gate()
    patch_projections()
    patch_ark_layer()
    patch_analyze_valve()


if __name__ == "__main__":
    main()
