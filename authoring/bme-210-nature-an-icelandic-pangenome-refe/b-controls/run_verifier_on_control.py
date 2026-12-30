#!/usr/bin/env python3
"""Helper to inject a control variant into /workspace/src inside an ephemeral container and run /tests/test.sh."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_SRC = Path("/workspace/src")
CONTROLS_DIR = Path("/controls")


def get_prefix(path: Path) -> str:
    txt = path.read_text()
    marker = '#include "kernel.hpp"\n'
    return txt[: txt.index(marker) + len(marker)]


def apply_control(mode: str):
    if mode == "nop":
        return
    if mode == "standalone_bypass":
        # Modify fixed driver.cpp (bypassing upstream minimizer anchoring)
        drv = WORKSPACE_SRC / "driver.cpp"
        drv.write_text(drv.read_text() + "\n// unauthorized bypass\n")
        return
    if mode == "window_bypass":
        # Keep fixed files intact, but ignore Candidate windows and return uniform scores/priors
        sp = get_prefix(WORKSPACE_SRC / "sequence_utils.cpp")
        ap = get_prefix(WORKSPACE_SRC / "alignment_utils.cpp")
        (WORKSPACE_SRC / "sequence_utils.cpp").write_text(
            sp + "namespace panel { Row extend(const Library&, const End&, const End&, const std::vector<Candidate>& c) { return Row(c.size(), 0.0); } }\n"
        )
        (WORKSPACE_SRC / "alignment_utils.cpp").write_text(
            ap + "namespace panel { Calls resolve(const Family& f) { return {Matrix(f.member.size(), Row(f.loci*f.h, 1.0/(f.loci*f.h))), Matrix(4, f.frequency)}; } }\n"
        )
        return

    mapping = {
        "blind_ref": ("blind_reference/extend_body.cpp", "blind_reference/resolve_body.cpp"),
        "strong_em_decoupled": ("blind_reference/extend_body.cpp", "control_strong_competent_baseline/resolve_body.cpp"),
        "strong_ungapped": ("control_strong_ungapped_exact_family/extend_body.cpp", "blind_reference/resolve_body.cpp"),
        "strong_map_trio": ("blind_reference/extend_body.cpp", "control_strong_map_trio/resolve_body.cpp"),
        "decoupled_static": ("control_decoupled_static/extend_body.cpp", "control_decoupled_static/resolve_body.cpp"),
    }
    sb, ab = mapping[mode]
    sp = get_prefix(WORKSPACE_SRC / "sequence_utils.cpp")
    ap = get_prefix(WORKSPACE_SRC / "alignment_utils.cpp")
    (WORKSPACE_SRC / "sequence_utils.cpp").write_text(sp + (CONTROLS_DIR / sb).read_text())
    (WORKSPACE_SRC / "alignment_utils.cpp").write_text(ap + (CONTROLS_DIR / ab).read_text())


def main():
    mode = sys.argv[1]
    apply_control(mode)
    subprocess.run(["/tests/test.sh"], check=True)
    res = json.loads(Path("/logs/verifier/results.json").read_text())
    reward = Path("/logs/verifier/reward.txt").read_text().strip()
    print(f"CONTROL={mode} REWARD={reward} PASS={res['counts']['pass']}/{res['counts']['total']} ELAPSED={res['elapsed_sec']}s")
    p = res["families"].get("pooled_sla", {})
    if "metrics" in p:
        m = p["metrics"]
        h = p["headroom_pct"]
        print(f"  POOLED: Loc={m['Location']:.4f}({h['Location']:+.1f}%) Path={m['Path']:.4f}({h['Path']:+.1f}%) "
              f"Minor={m['Minor']:.4f}({h['Minor']:+.1f}%) Trans={m['Transmission']:.4f}({h['Transmission']:+.1f}%) "
              f"Dos={m['Dosage']:.4f}({h['Dosage']:+.1f}%) gen={m['gen_sec']}s")
    for k, v in res["families"].items():
        if k.startswith("regime_") and "metrics" in v:
            m = v["metrics"]
            h = v["headroom_pct"]
            st = "PASS" if v["passed"] else "FAIL"
            print(f"  {k:<36} [{v['tier'][:3]}] {st:<4} Loc={m['Location']:.4f}({h['Location']:+.1f}%) "
                  f"Path={m['Path']:.4f}({h['Path']:+.1f}%) Minor={m['Minor']:.4f}({h['Minor']:+.1f}%) "
                  f"Trans={m['Transmission']:.4f}({h['Transmission']:+.1f}%) Dos={m['Dosage']:.4f}({h['Dosage']:+.1f}%) t={m['runtime_sec']:.1f}s")
        elif not v.get("passed", False):
            print(f"  {k:<36} FAIL: {v.get('detail', v.get('compile_detail', ''))}")


if __name__ == "__main__":
    main()
