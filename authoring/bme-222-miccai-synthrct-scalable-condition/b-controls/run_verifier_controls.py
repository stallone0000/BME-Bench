"""End-to-end test harness running /tests/test.sh against nop, bypass, naive, strong controls, and ref_full."""
from __future__ import annotations

import json
import os
import subprocess
import sys

ORIG_FUSION_PATH = "/workspace/fusion.py"
MARKER = "    def _build_svf_canvas"


def make_fusion_source(control_name: str, protected_suffix: str) -> str:
    return f'''"""Control wrapper for {control_name}."""
import sys
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

if "/bcontrols" not in sys.path:
    sys.path.insert(0, "/bcontrols")
from solvers import make_decoder_class

_IMPL_CLS = make_decoder_class("{control_name}")


class Decoder:
    def __init__(self):
        self._impl = _IMPL_CLS()

    def calibrate(self, scan):
        return self._impl.calibrate(scan)

    def residual(self, canvas):
        return self._impl.residual(canvas)

    def predict(self, merged, ct, lung, code, query, spacing):
        return self._impl.predict(merged, ct, lung, code, query, spacing)

{protected_suffix}'''


def run_one(name: str, orig_fusion_bytes: bytes, protected_suffix: str):
    if name == "ctrl_nop":
        with open(ORIG_FUSION_PATH, "wb") as f:
            f.write(orig_fusion_bytes)
    else:
        src = make_fusion_source(name, protected_suffix)
        with open(ORIG_FUSION_PATH, "w", encoding="utf-8") as f:
            f.write(src)

    os.makedirs("/logs/verifier", exist_ok=True)
    for fn in ("results.json", "reward.txt"):
        p = f"/logs/verifier/{fn}"
        if os.path.exists(p):
            os.remove(p)

    proc = subprocess.run(["/tests/test.sh"], capture_output=True, text=True)
    reward = open("/logs/verifier/reward.txt").read().strip()
    res = json.load(open("/logs/verifier/results.json"))
    failed_fams = [k for k, v in res["families"].items() if not v["ok"]]
    pooled_cases = {c["id"]: c.get("metrics", {}) for c in res["cases"] if c["family"] == "pooled_sla"}
    ab = [c for c in res["cases"] if c["id"] == "antibypass_probe"]
    ab_str = f"ab_pass={ab[0]['pass']} ratio={ab[0].get('metrics', {}).get('response_ratio')}" if ab else "ab=N/A"
    print(
        f"[{name:24s}] reward={reward} | pass={res['counts']['pass']:2d}/{res['counts']['total']:2d} "
        f"| time={res['elapsed_sec']:5.1f}s | rss={res['peak_rss_mb']:5.1f}MB | {ab_str} "
        f"| failed_fams({len(failed_fams)})={failed_fams[:5]}"
    )
    if pooled_cases:
        p_str = ", ".join(
            f"{k.replace('pooled_', '')}={v.get('value')}({v.get('headroom_pct')}%)"
            for k, v in pooled_cases.items()
        )
        print(f"    pooled: {p_str}")
    return {"name": name, "reward": float(reward), "counts": res["counts"], "elapsed_sec": res["elapsed_sec"], "peak_rss_mb": res["peak_rss_mb"], "failed_families": failed_fams, "pooled": pooled_cases, "antibypass": ab[0] if ab else None}


def main():
    orig_bytes = open(ORIG_FUSION_PATH, "rb").read()
    orig_text = orig_bytes.decode("utf-8")
    idx = orig_text.index(MARKER)
    protected_suffix = orig_text[idx:]

    controls = sys.argv[1:] if len(sys.argv) > 1 else [
        "ctrl_nop",
        "ctrl_bypass",
        "ctrl_naive_linear",
        "ctrl_strong_vel_nav",
        "ctrl_strong_bch1",
        "ctrl_strong_isotropic",
        "ctrl_strong_no_smooth",
        "ctrl_strong_nofeather",
        "ref_full",
    ]
    out = []
    try:
        for name in controls:
            out.append(run_one(name, orig_bytes, protected_suffix))
    finally:
        with open(ORIG_FUSION_PATH, "wb") as f:
            f.write(orig_bytes)

    with open("/tmp/control_summary.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
