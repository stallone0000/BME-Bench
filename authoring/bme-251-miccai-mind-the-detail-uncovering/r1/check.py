"""Recompute acceptance margins directly from the archived verifier results."""

from pathlib import Path
import json, re, hashlib, sys

d = Path(__file__).resolve().parent
a = d.parent
t = a.parents[1] / "tasks" / a.name
controls = ["r0_winner", "strong_competent_baseline", "decoupled_or_static", "standalone_bypass", "nop"]
labels = ["dev", "fresh1", "fresh2", "repeat"]


def load(label):
    path = d / label / "logs"
    raw = json.loads((path / "results.json").read_text())
    v = raw["meta"]
    log = (path / "run.log").read_text()
    candidate = (
        a / "a-controls" / label / "method.py" if label in controls else t / "solution/search.py"
    )
    assert log.startswith(hashlib.sha256(candidate.read_bytes()).hexdigest())
    assert raw["families"]["F1_integrity_and_anti_bypass"]["pass"]
    assert raw["families"]["F2_determinism_and_isolation"]["pass"]
    wall = re.search(r"real\s+(\d+)m([\d.]+)s", log)
    sec = 60 * int(wall[1]) + float(wall[2])
    head = {}
    for r, values in [*v["regimes"].items(), ("pool", v["pooled"])]:
        name = "F9_pooled_sla" if r == "pool" else f"F{4 + int(r)}_regime_{r}"
        lim = raw["families"][name]["limits"]
        head[r] = {k: 100 * (1 - val / lim[k]) for k, val in values.items()}
        assert (min(head[r].values()) >= 0) == raw["families"][name]["pass"]
    phys = {
        k: 100
        * (
            1
            - max([v[k]] + [row["detail"][k] for row in raw["cases"] if row["family"].startswith("F3")])
            / lim
        )
        for k, lim in [("max_res", 0.258), ("max_disp", 2.49)]
    }
    all_m = [x for r in head.values() for x in r.values()] + list(phys.values())
    v.update(
        headroom_pct=head,
        physical_pct=phys,
        minimum=min(all_m),
        maximum=max(all_m),
        failures=[int(r) for r in "1234" if min(head[r].values()) < 0],
        reward=float((path / "reward.txt").read_text()),
        wall=sec,
        runtime_factor=600 / sec,
        counts=raw["counts"],
    )
    print(
        label,
        v["reward"],
        v["counts"],
        v["failures"],
        round(sec, 3),
        round(min(all_m), 3),
        round(max(all_m), 3),
        v["physical_pct"],
    )
    if label in controls:
        assert v["reward"] == 0 and len(v["failures"]) == 4
    else:
        assert v["reward"] == 1 and v["runtime_factor"] >= 4
    return v


if __name__ == "__main__":
    evidence = {k: load(k) for k in (sys.argv[1:] or labels + controls)}
    if len(evidence) == len(labels + controls):
        (d / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        for k in labels:
            assert evidence[k]["minimum"] >= 15 and evidence[k]["maximum"] <= 24, (
                k,
                evidence[k]["headroom_pct"],
            )
