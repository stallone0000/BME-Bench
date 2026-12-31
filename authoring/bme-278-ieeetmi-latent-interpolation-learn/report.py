"""Regenerate the private repair report from locked Docker verifier output."""

import json
import re
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
results = root / "results" / "release"
oracle = ["dev1", "dev2", "fresh1", "fresh2", "confirm1", "confirm2"]
controls = [
    "nop",
    "standalone_bypass",
    "decoupled_or_static",
    "strong_competent_baseline",
]
data = {
    name: json.loads((results / (name + ".json")).read_text())
    for name in oracle + controls
}
summary = {n: d["summary"] for n, d in data.items()}
resources = {}
for name, d in data.items():
    assert d["counts"]["total"] == 109 and d["families"]["integrity"]["pass"] == 4
    assert d["reward"] == float(name in oracle)
    raw = (results / (name + ".stderr")).read_text()
    sec, peak = re.search(r"seconds (\d+) peak (\d+)", raw).groups()
    resources[name] = (int(sec), int(peak) / 2**20)
    assert int(peak) <= 3 * 2**30
    assert summary[name]["pooled_caps"] == summary["dev1"]["pooled_caps"]
    assert summary[name]["regime_caps"] == summary["dev1"]["regime_caps"]
for a, b in (("dev1", "dev2"), ("fresh1", "fresh2"), ("confirm1", "confirm2")):
    for key in ["prediction_sha256", "regime_means", "pooled"]:
        assert summary[a][key] == summary[b][key]
assert summary["dev1"]["prediction_sha256"] != summary["fresh1"]["prediction_sha256"]
keys = list(summary["dev1"]["pooled"])
labels = ["Anchor", "Missing", "Edge", "Cine", "Blood", "Area"]
strong = controls[-1]
fail = {}
for k, row in summary[strong]["regime_means"].items():
    fail[k] = [
        label
        for m, label in zip(keys, labels)
        if row[m] > summary[strong]["regime_caps"][m]
    ]
assert sum(len(v) >= 2 for v in fail.values()) >= 4
lines = [(root / "architecture.md").read_text().rstrip()]
add = lines.append
add("""
## Dual locks

Values are errors. Headroom equals 100 × (1 − error / cap). Each regime row reports the largest fraction of its limit among the 16 two-exam means. The grader compares unrounded values. Area is in mm².

|Lock|Metric|Cap|Dev|Margin|Fresh|Margin|Confirm|Margin|
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
for kind in ("pooled", "regime"):
    for m, label in zip(keys, labels):
        cap = summary["dev1"][kind + "_caps"][m]
        text = f"|{kind}|{label}|{cap}|"
        for n in ["dev1", "fresh1", "confirm1"]:
            s = summary[n]
            v = (
                s["pooled"][m]
                if kind == "pooled"
                else max(row[m] for row in s["regime_means"].values())
            )
            text += f"{v:.8g}|"
            text += f"{100 * (1 - v / cap):.2f}%|"
        add(text)
add("""
For each metric, the smaller of the two margins identifies the binding lock. The table below reports this value. In the confirmation suite the absolute worst-regime area margin exceeds the 24% target at 26.07%. The pooled area margin of 22.12% binds. No threshold was refitted to the confirmation set.

|Suite|Anchor|Missing|Edge|Cine|Blood|Area|
|---|---:|---:|---:|---:|---:|---:|""")
for n in ["dev1", "fresh1", "confirm1"]:
    s = summary[n]
    headroom = []
    for key in keys:
        fraction = max(
            s["pooled"][key] / s["pooled_caps"][key],
            max(r[key] for r in s["regime_means"].values()) / s["regime_caps"][key],
        )
        headroom.append(100 * (1 - fraction))
    assert all(15 <= v <= 24 for v in headroom)
    add("|" + n + "|" + "|".join(f"{v:.2f}%" for v in headroom) + "|")
add("""
## Docker results

Every run checks four integrity conditions, three interface, replay and resource conditions, 96 regime limits and six pooled limits. The grader reports combined peak process RSS. The cgroup peak is a separate measurement. Resource limits are operational safeguards. Timing includes the test script in the wall column.

|Run|Reward|Checks passed|Failed regimes|Grader s|Wall s|RSS MiB|Cgroup MiB|
|---|---:|---:|---:|---:|---:|---:|---:|""")
for n, d in data.items():
    s = summary[n]
    misses = sum(v["fail"] > 0 for k, v in d["families"].items() if k.startswith("R"))
    sec, peak = resources[n]
    add(
        f"|{n}|{d['reward']}|{d['counts']['pass']}/109|{misses}/16|{s['elapsed_sec']}|{sec}|{s['combined_peak_rss_mib']}|{peak:.1f}|"
    )
add("""
Both runs of each suite produced identical complete float32 predictions and identical unrounded metrics. The three suites have distinct digests. The grader also replays two exams in reverse order in a fresh worker. All oracle exams met shape, type, range, finiteness, read-only acquisition and exact anchor retention checks. Each of these checks is binary.

|Suite|Dense output SHA-256|
|---|---|""")
for n in ["dev1", "fresh1", "confirm1"]:
    add(f"|{n}|{summary[n]['prediction_sha256']}|")
add("""
## Discrimination

The untouched starter and standalone cubic reconstruction leave mandatory hooks unimplemented. The latter supplies an independent reconstruction entry point that the locked driver never calls. Both pass integrity but have no scorable dense output. The static control uses magnitude averaging after repeat IFFTs and unmodified endpoint conditions. The strongest control uses the repaired acquisition exactly, bidirectional Farneback on magnitudes scaled by 255, two inverse-coordinate updates, cubic remapping and five relaxed fixed-point updates through the actual four-step sampler at each level. It has the same access to the model and the same resource limits. Its window and pyramid choices are documented in a-controls/farneback.py. The independent report specified the baseline class and scaling but did not supply its exact implementation.

|Candidate or regime|Anchor|Missing|Edge|Cine|Blood|Area|Exceeded limits|
|---|---:|---:|---:|---:|---:|---:|---|""")


def row(name, r, bad):
    add(
        "|"
        + name
        + "|"
        + "|".join(f"{r[m]:.7g}" for m in keys)
        + "|"
        + (", ".join(bad) or "None")
        + "|"
    )


for n in controls[2:]:
    s = summary[n]
    row(
        n + " pooled",
        s["pooled"],
        [l for l, m in zip(labels, keys) if s["pooled"][m] > s["pooled_caps"][m]],
    )
for k, v in summary[strong]["regime_means"].items():
    row(k, v, fail[k])
add(f"""
The strong control fails {sum(bool(v) for v in fail.values())} regimes, including {sum(len(v) >= 2 for v in fail.values())} with at least two simultaneous violations. On the original twelve profiles alone, the repaired oracle and control have these pooled values against the new limits.

|Original subset|Anchor|Missing|Edge|Cine|Blood|Area|Exceeded pooled limits|
|---|---:|---:|---:|---:|---:|---:|---|""")
for n in ["dev1", strong]:
    s = summary[n]
    vals = {m: mean(r[m] for r in list(s["regime_means"].values())[:12]) for m in keys}
    row(n, vals, [l for l, m in zip(labels, keys) if vals[m] > s["pooled_caps"][m]])
(root / "A-REPORT.md").write_text("\n".join(lines) + "\n")
