import json
import sys
from pathlib import Path


def load(name):
    return json.loads(
        (Path(__file__).parent / "repair" / name / "results.json").read_text()
    )


def axes(data):
    m = data["metrics"]
    return list(m["pooled"].values()) + [r["value"] for r in m["worst_regime"].values()]


def caps(data):
    m = data["metrics"]
    return list(m["pooled_ceilings"].values()) + list(m["max_regime_ceilings"].values())


def margins(data):
    return [100 * (1 - x / y) for x, y in zip(axes(data), caps(data))]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        data = load(name)
        print(name, data["counts"], data["timing"])
        print("loss", *[round(x, 6) for x in axes(data)])
        print("slack", *[round(x, 2) for x in margins(data)])
        for r, v in data["metrics"]["regimes"].items():
            if v["safety_fail"] or r.startswith(("R01", "R02", "R03", "R04")):
                print(r, v["safety_fail"], *[round(x, 5) for x in list(v.values())[4:]])
        for c in data["cases"]:
            if not c["passed"] and ("safety" in c["id"] or "F01" in c["family"]):
                print(c["id"], c["detail"][:250])
