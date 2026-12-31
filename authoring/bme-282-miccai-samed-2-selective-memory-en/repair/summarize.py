import json
import sys
from pathlib import Path

for path in sys.argv[1:]:
    d = json.loads(Path(path).read_text())
    print(Path(path).name, d["counts"])
    for k, v in d["metrics"]["regimes"].items():
        print(k[:3], *(f"{x:.6f}" for x in v.values()))
    print("avg", *(f"{x['value']:.6f}" for x in d["metrics"]["pooled"].values()))
