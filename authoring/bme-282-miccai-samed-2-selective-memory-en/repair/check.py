import json
import sys
from pathlib import Path

a = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    d = json.loads((a / (name + ".json")).read_text())
    print(name, d["counts"], d["elapsed_sec"])
    for k, p in d["metrics"]["pooled"].items():
        slacks = [
            (100 * (1 - c["value"] / c["ceiling"]), c["name"][:3])
            for c in d["cases"]
            if c["name"].startswith("R") and c["name"].endswith(k)
        ]
        print(k, f"{p['value']:.8f} {p['headroom_pct']:.2f}%", min(slacks))
