import json
from pathlib import Path

names = ("lateral", "superior", "oblique", "thin_target", "volume_shift", "six_field")


def save(rows, extra=None):
    log = Path("/logs/verifier")

    def counts(items):
        n = sum(r["pass"] for r in items)
        return dict(total=len(items), **{"pass": n, "fail": len(items) - n})

    obj = dict(
        counts=counts(rows),
        families={f: counts(rows[2 * i : 2 * i + 2]) for i, f in enumerate(names)},
        cases=rows,
    )
    obj.update(extra or {})
    (log / "tmp").write_text(json.dumps(obj, allow_nan=False, indent=2))
    (log / "tmp").replace(log / "results.json")
    if obj["counts"]["pass"] == 12 and obj.get("complete"):
        (log / "reward.txt").write_text("1.0\n")


rows = [
    {"id": i, "family": names[i // 2], "pass": False, "errors": ["incomplete"]}
    for i in range(12)
]
if __name__ == "__main__":
    save(rows)
