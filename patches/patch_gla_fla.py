"""Surgically add headwise_output_gate (RoGLA) to fla/models/gla and fla/layers/gla.py."""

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


# 1. configuration_gla.py
patch_file(
    "fla/models/gla/configuration_gla.py",
    "        use_output_gate: bool = True,\n        clamp_min: Optional[float] = None,",
    "        use_output_gate: bool = True,\n        headwise_output_gate: bool = False,\n        clamp_min: Optional[float] = None,",
)
patch_file(
    "fla/models/gla/configuration_gla.py",
    "        self.use_output_gate = use_output_gate\n        self.clamp_min = clamp_min",
    "        self.use_output_gate = use_output_gate\n        self.headwise_output_gate = bool(headwise_output_gate)\n        self.clamp_min = clamp_min",
)

# 2. modeling_gla.py
patch_file(
    "fla/models/gla/modeling_gla.py",
    "                use_output_gate=config.use_output_gate,\n                gate_fn=config.hidden_act,",
    "                use_output_gate=config.use_output_gate,\n                headwise_output_gate=getattr(config, 'headwise_output_gate', False),\n                gate_fn=config.hidden_act,",
)

# 3. fla/layers/gla.py
patch_file(
    "fla/layers/gla.py",
    "        use_output_gate: bool = True,\n        gate_fn: str = 'swish',",
    "        use_output_gate: bool = True,\n        headwise_output_gate: bool = False,\n        gate_fn: str = 'swish',",
)
patch_file(
    "fla/layers/gla.py",
    "        self.use_output_gate = use_output_gate\n\n        self.key_dim",
    "        self.use_output_gate = use_output_gate\n        self.headwise_output_gate = bool(headwise_output_gate)\n\n        self.key_dim",
)
patch_file(
    "fla/layers/gla.py",
    "        self.o_proj = Linear({\"output\": Projection(self.value_dim, hidden_size)}, pack=False)",
    """        self.o_proj = Linear({"output": Projection(self.value_dim, hidden_size)}, pack=False)
        if self.headwise_output_gate and not self.use_output_gate:
            self.g_head_proj = nn.Linear(hidden_size, self.num_heads, bias=True)
        else:
            self.g_head_proj = None""",
)
patch_file(
    "fla/layers/gla.py",
    "        else:\n            o = rearrange(self.g_norm(o), '... h d -> ... (h d)')",
    """        else:
            o = self.g_norm(o)
            if self.g_head_proj is not None:
                o = o * torch.sigmoid(self.g_head_proj(hidden_states)).unsqueeze(-1).to(o.dtype)
            o = rearrange(o, '... h d -> ... (h d)')""",
)

print("All GLA patches applied cleanly!")
