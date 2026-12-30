"""Helper script to summarize verifier results.json cleanly."""
import json
import sys

d = json.load(open(sys.argv[1]))
print(f"counts={d['counts']} reward={d['reward']} elapsed={d['elapsed_sec']}s")
for fname, fstats in d["families"].items():
    print(f"  FAMILY {fname:30s}: {fstats['pass']}/{fstats['total']} pass (fail={fstats['fail']})")
for k, v in d.get("pooled_summary", {}).items():
    print(
        f"  POOLED {k:16s}: {v['pooled']:.5f}/{v['pooled_limit']:.5f} ({v['pooled_headroom_pct']:+6.2f}%)  "
        f"maxR: {v['max_regime']:.5f}/{v['regime_limit']:.5f} ({v['regime_headroom_pct']:+6.2f}%)"
    )
for c in d["cases"]:
    if c["family"] == "F6_regime_accuracy" and "metrics" in c.get("details", {}):
        m = c["details"]["metrics"]
        print(
            f"  {c['name']:30s} dd={m['disc_dice_loss']:.5f} cd={m['cup_dice_loss']:.5f} "
            f"tail={m['boundary_tail']:.4f} rim={m['rim_error']:.4f} disp={m['displacement']:.4f} "
            f"fail={c['details']['failed_axes']}"
        )
    elif not c["passed"] and c["family"] != "F6_regime_accuracy":
        print(f"  FAIL {c['family']}::{c['name']} -> {c.get('details')}")
