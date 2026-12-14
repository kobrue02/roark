"""Surgically add RoArk options (headwise_output_gate, lin_qk_bias, batch_pooled_budget) to goombalab/ark."""

from pathlib import Path

ROOT = Path.home() / "ark_fla"


def patch_file(rel: str, old: str, new: str) -> None:
    p = ROOT / rel
    txt = p.read_text()
    if new in txt:
        print(f"[skip] already patched {rel}")
        return
    assert old in txt, f"Target snippet not found in {rel}"
    p.write_text(txt.replace(old, new, 1))
    print(f"[ok] patched {rel}")


# 1. configuration_ark.py
patch_file(
    "fla/models/ark/configuration_ark.py",
    "        use_output_gate: bool = True,\n        use_output_norm: bool = True,",
    "        use_output_gate: bool = True,\n        headwise_output_gate: bool = False,\n        lin_qk_bias: bool = False,\n        batch_pooled_budget: bool = False,\n        use_output_norm: bool = True,",
)
patch_file(
    "fla/models/ark/configuration_ark.py",
    "        self.use_output_gate = use_output_gate\n        self.use_output_norm = use_output_norm",
    "        self.use_output_gate = use_output_gate\n        self.headwise_output_gate = bool(headwise_output_gate)\n        self.lin_qk_bias = bool(lin_qk_bias)\n        self.batch_pooled_budget = bool(batch_pooled_budget)\n        self.use_output_norm = use_output_norm",
)

# 2. modeling_ark.py: pass new flags to Ark(...)
patch_file(
    "fla/models/ark/modeling_ark.py",
    "            use_output_gate=config.use_output_gate,\n            use_output_norm=config.use_output_norm,",
    "            use_output_gate=config.use_output_gate,\n            headwise_output_gate=config.headwise_output_gate,\n            lin_qk_bias=config.lin_qk_bias,\n            use_output_norm=config.use_output_norm,",
)

# 3. fla/layers/ark.py
patch_file(
    "fla/layers/ark.py",
    "        use_output_gate: bool,\n        norm_eps: float,",
    "        use_output_gate: bool,\n        norm_eps: float,\n        headwise_output_gate: bool = False,\n        lin_qk_bias: bool = False,",
)
patch_file(
    "fla/layers/ark.py",
    "        self.use_output_gate = use_output_gate\n        self.use_output_norm = use_output_norm",
    "        self.use_output_gate = use_output_gate\n        self.headwise_output_gate = bool(headwise_output_gate)\n        self.lin_qk_bias = bool(lin_qk_bias)\n        self.use_output_norm = use_output_norm",
)
patch_file(
    "fla/layers/ark.py",
    "        if use_output_norm:\n            self.o_norm = (",
    """        if self.headwise_output_gate and not self.use_output_gate:
            self.g_head_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        else:
            self.g_head_proj = None
        if self.lin_qk_bias:
            self.q_lin_bias = nn.Parameter(torch.zeros(1, 1, self.num_heads, self.head_qk_dim))
            self.k_lin_bias = nn.Parameter(torch.zeros(1, 1, self.num_kv_heads, self.head_qk_dim))
            self.q_lin_bias._no_weight_decay = True
            self.k_lin_bias._no_weight_decay = True
        else:
            self.q_lin_bias = None
            self.k_lin_bias = None

        if use_output_norm:
            self.o_norm = (""",
)
patch_file(
    "fla/layers/ark.py",
    """        if self.use_output_norm:
            if gate is None:
                output = self.o_norm(output, workspace=norm_workspace)
            else:
                output = rms_norm_with_projected_gate(self.o_norm, output, gate)
        elif gate is not None:
            output = output * F.silu(gate)""",
    """        if self.use_output_norm:
            if gate is None:
                output = self.o_norm(output, workspace=norm_workspace)
            else:
                output = rms_norm_with_projected_gate(self.o_norm, output, gate)
        elif gate is not None:
            output = output * F.silu(gate)

        if self.g_head_proj is not None:
            h_gate = torch.sigmoid(self.g_head_proj(hidden_states)).unsqueeze(-1)
            output = output * h_gate.to(output.dtype)""",
)

# 4. fla/ops/ark/qk_normalization.py: apply optional lin_qk_bias after QK norm
patch_file(
    "fla/ops/ark/qk_normalization.py",
    "    if recurrent_features is None:\n        recurrent_features = (layer.log_feature_fn(q_pre), layer.log_feature_fn(k_pre))\n        if bf16_logs:\n            recurrent_features = tuple(feature.to(torch.bfloat16) for feature in recurrent_features)\n    return ArkNormalizedFeatures(q, k, recurrent_features, q_pre, k_pre)",
    """    if getattr(layer, "lin_qk_bias", False):
        q_pre = q_pre + layer.q_lin_bias.to(q_pre.dtype)
        k_pre = k_pre + layer.k_lin_bias.to(k_pre.dtype)
        recurrent_features = (layer.log_feature_fn(q_pre), layer.log_feature_fn(k_pre))
        if bf16_logs:
            recurrent_features = tuple(feature.to(torch.bfloat16) for feature in recurrent_features)
    elif recurrent_features is None:
        recurrent_features = (layer.log_feature_fn(q_pre), layer.log_feature_fn(k_pre))
        if bf16_logs:
            recurrent_features = tuple(feature.to(torch.bfloat16) for feature in recurrent_features)
    return ArkNormalizedFeatures(q, k, recurrent_features, q_pre, k_pre)""",
)


# 5. fla/ops/ark/qk_normalization.py: keep preactivations in eval and fall back in decode when lin_qk_bias=True
patch_file(
    "fla/ops/ark/qk_normalization.py",
    "keep_preactivations = retain_preactivations or layer.training or torch.is_grad_enabled()",
    "keep_preactivations = retain_preactivations or layer.training or torch.is_grad_enabled() or getattr(layer, \"lin_qk_bias\", False)",
)
patch_file(
    "fla/ops/ark/qk_normalization.py",
    "    if not layer.qk_norm or mode not in (\"1+elu\", \"relu\", \"exp\"):",
    "    if not layer.qk_norm or mode not in (\"1+elu\", \"relu\", \"exp\") or getattr(layer, \"lin_qk_bias\", False):",
)

print("All patches applied cleanly!")
