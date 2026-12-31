"""Compare score utilization across all available locked evaluations."""

import json
from pathlib import Path

folder = Path(__file__).resolve().parent / "results" / "release"
for f in sorted(folder.glob("*.json")):
    if not f.stat().st_size:
        continue
    d = json.loads(f.read_text())
    s = d["summary"]
    print(f.stem, d["counts"], s["elapsed_sec"], s["combined_peak_rss_mib"])
    if not s["pooled"]:
        continue
    print(s["prediction_sha256"])
    print("Margin by pooled then worst regime")
    for k, v in s["pooled"].items():
        cap = s["pooled_caps"][k]
        ratio, reg = max(
            (row[k] / s["regime_caps"][k], r) for r, row in s["regime_means"].items()
        )
        print(k, round(100 - 100 * v / cap, 2), round(100 - 100 * ratio, 2), reg)
