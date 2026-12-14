"""Print a side-by-side comparison table across trained Ark / RoArk runs.

Reads each run's args.json, log.jsonl (val_loss, val_loss_2x, passkey), and eval_report.json
(lm-eval core zero-shot, recall tasks, and RULER NIAH-1/2/3).

Usage:
    .venv/bin/python compare_evals.py runs_400m/*/seed0
    .venv/bin/python compare_evals.py runs_800m/*/seed0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_last_eval(log_path: Path) -> dict:
    if not log_path.exists():
        return {}
    out = {}
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for k in ("val_loss", "val_loss_2x", "ark_kv_frac", "tok_per_s"):
            if k in rec:
                out[k] = rec[k]
    return out


def fmt(val, scale: float = 1.0, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * scale:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+", type=Path)
    args = ap.parse_args()

    rows = []
    for d in args.run_dirs:
        if not d.exists():
            continue
        rargs = json.loads((d / "args.json").read_text()) if (d / "args.json").exists() else {}
        lstat = load_last_eval(d / "log.jsonl")
        erep = json.loads((d / "eval_report.json").read_text()) if (d / "eval_report.json").exists() else {}
        lm = erep.get("lm_eval", {})
        tasks = lm.get("tasks", {})
        niah = erep.get("niah", {}).get("results", {})

        def tscore(name: str):
            m = tasks.get(name, {})
            return m.get("acc_norm,none", m.get("acc,none", m.get("exact_match,none", m.get("contains,none"))))

        def nscore(task: str, length: str):
            return niah.get(task, {}).get(length, {}).get("em")

        rows.append(
            {
                "run": rargs.get("run_name", d.parent.name),
                "params": f"{rargs.get('nparams', 0) / 1e6:.1f}M" if rargs.get("nparams") else "-",
                "val": fmt(lstat.get("val_loss"), 1.0, 4),
                "val2x": fmt(lstat.get("val_loss_2x"), 1.0, 4),
                "core": fmt(lm.get("core_avg_acc"), 100.0, 1),
                "lmb": fmt(tscore("lambada_openai"), 100.0, 1),
                "piqa": fmt(tscore("piqa"), 100.0, 1),
                "hs": fmt(tscore("hellaswag"), 100.0, 1),
                "wg": fmt(tscore("winogrande"), 100.0, 1),
                "arce": fmt(tscore("arc_easy"), 100.0, 1),
                "arcc": fmt(tscore("arc_challenge"), 100.0, 1),
                "n1_2k": fmt(nscore("niah_1_repeat_num", "2048"), 100.0, 0),
                "n1_4k": fmt(nscore("niah_1_repeat_num", "4096"), 100.0, 0),
                "n2_4k": fmt(nscore("niah_2_essay_num", "4096"), 100.0, 0),
                "n3_4k": fmt(nscore("niah_3_essay_uuid", "4096"), 100.0, 0),
            }
        )

    cols = [
        ("run", 18), ("params", 7), ("val", 7), ("val2x", 7), ("core", 5),
        ("lmb", 5), ("piqa", 5), ("hs", 5), ("wg", 5), ("arce", 5), ("arcc", 5),
        ("n1_2k", 5), ("n1_4k", 5), ("n2_4k", 5), ("n3_4k", 5),
    ]
    header = " | ".join(k.ljust(w) for k, w in cols)
    sep = "-|-".join("-" * w for _, w in cols)
    print(header)
    print(sep)
    for r in rows:
        print(" | ".join(str(r[k]).ljust(w) for k, w in cols))


if __name__ == "__main__":
    main()
