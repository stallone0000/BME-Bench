"""Summarize the frozen repair. Refuse incomplete or inconsistent evidence."""

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

a = Path(__file__).resolve().parent
r = a / "repair"
t = a.parents[1] / "tasks" / a.name


def read(name):
    return json.loads((r / (name + ".json")).read_text())


def peak(name):
    return (
        int((r / (name + ".log")).read_text().split("\n{")[0].splitlines()[-1]) / 2**20
    )


def margin(d, m):
    return min(
        (100 * (1 - c["value"] / c["ceiling"]), c["name"][:3])
        for c in d["cases"]
        if c["name"].startswith("R") and c["name"].endswith(m)
    )


def fmt(numbers):
    return " / ".join(f"{v:.7f}" for v in numbers)


def values(d):
    return [v["value"] for v in d["metrics"]["pooled"].values()]


def misses(d):
    return [
        sum(
            not c["passed"]
            for c in d["cases"]
            if c["name"].startswith(f"R{i:02d}_") and "value" in c
        )
        for i in range(12)
    ]


def check_limits():
    verified = read("ceilings")
    tree = ast.parse((t / "tests/verify.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets[0].id in verified:
            assert (
                list(ast.literal_eval(node.value).values())
                == verified[node.targets[0].id]
            )
    table = [
        list(map(float, line.split("|")[-4:-1]))
        for line in (t / "environment/CONTRACT.md").read_text().splitlines()
        if line.startswith("| ") and "Loss (" not in line
    ]
    assert table == [list(row) for row in zip(*verified.values())]


check_limits()
for record in (r / "frozen.sha256").read_text().splitlines():
    expected, path = record.split(maxsplit=1)
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected
for item in ("stream.py", "bank.py", "adapter.py"):
    assert (t / "tests/ref" / item).read_bytes() == (
        t / "environment" / item
    ).read_bytes()


def without_limits(path):
    src = path.read_text()
    return src[: src.index("CEIL_POOLED = ")] + src[src.index("REGIME_FAMILY = ") :]


assert without_limits(t / "tests/verify.py") == without_limits(r / "previous/verify.py")
dev = read("reference-1")
metrics = list(dev["metrics"]["pooled"])
names = ["reference", "unseen"]
rss = []
for name in names:
    d = read(name + "-1")
    assert d["metrics"] == read(name + "-2")["metrics"]
    for i in (1, 2):
        name_i = name + "-" + str(i)
        x = read(name_i)
        execution = next(
            case
            for case in x["cases"]
            if case["name"] == "upstream_engine_execution_probe"
        )
        assert (
            "calls={'temporal_forward': 33, 'select_mem': 32, 'update_mem': 33}"
            in execution["detail"]
        )
        rss.append(float(re.search(r"peak_rss_mib=([\d.]+)", str(x["cases"]))[1]))
        assert rss[-1] < 3072
        assert (
            x["reward"] == 1
            and x["counts"]["pass"] == 89
            and x["elapsed_sec"] <= 120
            and peak(name_i) < 3072
        )
cmds = ["nop", "standalone_bypass", "decoupled_or_static", "strong_competent_baseline"]
assert all(read(c)["reward"] == 0 and read(c)["counts"]["total"] == 89 for c in cmds)
strong = read(cmds[-1])
damaged = sum(n >= 2 for n in misses(strong))
assert damaged >= 4
digest = hashlib.sha256((r / "fourth-lock/adapter.inc").read_bytes()).hexdigest()
new_digest = hashlib.sha256((t / "solution/adapter.inc").read_bytes()).hexdigest()
digest += hashlib.sha256((t / "solution/bank.inc").read_bytes()).hexdigest()
words = [int(digest[8 * i : 8 * i + 8], 16) for i in range(10)]
seeds = [20260401, int(new_digest[24:32], 16)]
regression = read("regression-1")
assert regression["metrics"]["regimes"] == read("regression-2")["metrics"]["regimes"]
assert values(regression) == values(read("regression-2"))
assert all(read(f"regression-{i}")["reward"] == 1 for i in (1, 2))
bright = read("bright")
assert bright["reward"] == 1 and bright["counts"]["pass"] == 89
limits = read("ceilings")["CEIL_POOLED"]
for record in [bright, regression]:
    assert all(x <= y for x, y in zip(values(record), limits))
for name in [*names, *cmds]:
    d = read(name + "-1" if name in names else name)
    if values(d):
        assert [v["ceiling"] for v in d["metrics"]["pooled"].values()] == limits
previous_seeds = (r / "before-barrier/frozen.sha256").read_text().split()[0]
for i in (1, 2, 3):
    prev = read(f"before-barrier/hold{i}-1")
    assert prev["metrics"] == read(f"before-barrier/hold{i}-2")["metrics"]
    assert prev["reward"] == float(i != 1)


def result(d, regime, metric):
    return next(
        value[metric]
        for key, value in d["metrics"]["regimes"].items()
        if key.startswith(regime)
    )


out = []


def emit(line=""):
    out.append(line)


emit("""# Role A repair verification

## System and repair

The read-only checkout and its contribution are mapped in PROVENANCE.md. This benchmark isolates the temporal block and confidence-based memory from the trained network. It uses no foundation weights or patient data. The ARM64 imaging base runs the small fixed PyTorch operators on CPU with zero GPU allocation.

The immutable stream consumes 33 acquisitions per study. Its convolution acts on the preceding and current frame. The resulting brightness and temporal change enter the decoder's normal-flow estimate. Image cosine and sigmoid confidence enter a stable top-three read. The paired contour and position gather supplies the opening anatomy, recent motion and a third motion or recurrent-phase observation. The full bank evaluates normalized contour similarities before the policy scores redundant or stale entries. The write still goes through the upstream incumbent comparison and paired removal and append. A separate executable cannot provide contours. Role B's instrumented probe counted 33 temporal forwards, 32 reads and 33 updates per study. Its pure-hook, study isolation, one-frame pipe, resource and hard geometry checks passed.

Three changes address the independent failure report.

1. Each ray has a fitted receive-field slope. Local angular estimates set the intensity priors on each frame. Asymmetric robust residual weights and a separate intraluminal signal check limit the influence of dark papillary tissue.
2. Outer initialization uses gradient magnitude. The two blurred tissue boundaries have independent fitted contrasts, including signed exterior contrast. A local window and free exterior slope reduce the influence of unrelated distant anatomy. There is no assumed distance to a further tissue boundary or fixed vector of tissue levels.
3. A periodic joint solve penalizes angular variation of the relative displacement. Its spatial operator removes the mean. Low exterior SNR increases the temporal weight of a moving forecast that combines the stored contours with a clipped proposal innovation. The mean wall mode remains data dependent. At each step a soft limit on isolated departures from the median relative displacement reduces capture by a second bright rim. A circular Lipschitz envelope preserves nesting, radial limits and angular continuity after float32 conversion.

## Original counterexamples

Mean signed errors in millimetres over frames 1–32 and 48 rays. The original column comes from B-REPORT.md. The repaired measurements in repair/regress.log use the original independent renderer and the final decoder.

|Study|Surface|Original|Repaired|
|---|---|---:|---:|
|R00 S4|inner|+0.539|+0.0916|
|R00 S2|outer|−0.756|+0.0248|
|R00 S7|outer|−0.444|+0.0085|
|R00 S9|outer|−0.712|−0.0344|

Eight additional independent analytic cines isolate the reported failure modes. They cross receive slopes of ±0.22 per 24 mm with wall-area changes of ±10% and two exterior polarity patterns. A further transition moves between 3.5 and 8.5 mm outside the wall. Despite lagged and biased hints, the largest absolute signed mean error was 0.103 mm on the inner surface and 0.096 mm on the outer surface. At peak contraction the predicted area change had the right sign in all eight cases and differed by at most 1.73 percentage points. These are diagnostic checks, separate from the reward. See repair/mechanism.py and repair/mechanism.log.

## Calibration and controls on information flow

The independent 89 checks, 120 studies, 12 regimes, 33-frame clock, geometry, reduction order, worker, probes, input generator and source references are preserved. In tests/verify.py only the three dictionaries of numeric ceilings changed. Each new ceiling is stricter. CONTRACT.md publishes the same values and clarifies signal polarity, area change, reference precision and history gaps. The full original verifier is preserved privately in repair/previous. The complete task tree passed audit.py, with nine public SHA-256 digests recorded in PUBLIC-HANDOFF.md.

The independent suite is now the development reference. The original limits gave the repaired system excess headroom. Calibration used the original studies and a seed 151558 rerender. After the initial solver freeze, the first additional validation draw, seed 1776802760, gave 28.37% tail and 31.78% wall-area headroom under the first revision. It is included in calibration and excluded from the final holdout. Logs and initial thresholds are in repair/first-lock. The initial solver stayed fixed for all ten draws in the calibration and regression record.

Three further calibration runs used hash words two through four. All 89 checks passed on each. The tightest wall-area guard left only 4.12% on one high-noise draw, while one pooled cavity margin reached 28.03%. The third revision allowed more measurement variation in the noncompound regime guards for wall area and Dice, tightened the pooled cavity lock and adjusted the other individual limits. All remain stricter than the original blind protocol. The three calibration draws and thresholds remain in repair/second-lock. They do not count toward final generalization.

The fifth through seventh draws passed every test but revealed strong variation in high-noise wall area. In repair/third-lock that regime left just 6.60% on one draw and a different draw had pooled wall-area headroom of 30.59%. The next revision tightened pooled wall area, Dice and tail distance. The per-regime ceilings accommodate the range of observed difficulties. Each calibration draw used to set any limit is identified below.

Words eight through ten of the initial decoder and bank digests gave two passes and one failure. Both repeats for seed 3656117 measured a wall-area loss of 0.049269 on R08, over the 0.045 guard. The decoder relied too heavily on the motion forecast where the external signal changed sign across sectors. I changed its confidence estimate to give complementary transitions of opposite polarity more weight. The same offset in myocardial intensity cannot explain those transitions together. This reduced R08 wall-area loss to 0.027827 under the unchanged ceiling. The two full verifier reruns of this regression passed. The implementation and original failing runs are in repair/fourth-lock. A comparison of the two implementations is available in repair/blur-old.log and repair/blur-new.log.

A subsequent validation with the first three digest words of the modified decoder passed two draws. On seed 1236516302 a second bright interface pulled the outer contour outward in two studies. Both runs failed only R02 tail distance at 0.822399 mm. The final median-centered update reduced the error to 0.673793 mm without changing the limits. The R03 regional-motion check was unchanged in the paired diagnostic. See repair/before-barrier and repair/interface-{old,new}.log. These draws also count as development data.

The first three consecutive 32-bit words of the final adapter digest produced three more draws. Each passed twice. With pooled wall area at 0.0218 one reached 30.54% headroom. I tightened that one ceiling to 0.0199 and rebuilt the image. Those draws are now calibration data in repair/wall-review. The decoder has remained byte-identical since that test. The final holdout uses the next consecutive 32-bit word of the same digest, reserved until the new threshold was fixed. Each draw rerenders all 120 studies and all five edge challenges. The edge seed advances by 598 as in the original renderer. The private runner replaces only the two seed defaults via a read-only Docker mount. Each repeat starts with a fresh workspace. No cross-seed averaging enters acceptance.

## Docker results

The prescribed development tag was built from environment/Dockerfile. All manual runs use two CPUs, the four thread caps at two, no network, automatic removal, read-only tests and solution mounts and a 3 GiB cgroup cap. The clock covers generation, worker execution and scoring. The memory column uses cgroup memory.peak. The independent RSS check is separate. The budget is 600 seconds.

|Suite|Master seed|Run|Reward|Cases|Seconds|Timeout factor|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name, seed_i in zip(names, seeds):
    for i in (1, 2):
        key = f"{name}-{i}"
        d = read(key)
        sec = d["elapsed_sec"]
        emit(
            f"|{name}|{seed_i}|{i}|{d['reward']:.1f}|{d['counts']['pass']}/89|{sec:.3f}|{600 / sec:.2f}×|{peak(key):.1f}|"
        )
emit(
    f"\nLargest worker peak RSS across the four runs was {max(rss):.1f} MiB. The final image ID is recorded in repair/build.log."
)
emit("""
Within each pair all 60 regime means and all five pooled means match exactly. Each run covers 3,840 scored frames. All integration and geometry checks passed with zero allowed failures. The engine stores at most eight entries and reads at most three. The fixed-source and replay probes test the documented execution path. They provide no general security guarantee.

## Continuous losses

Headroom is 100 × (1 − loss / ceiling). The binding regime for each metric has the largest loss-to-ceiling ratio, including the separate compound ceiling.

|Metric|Pooled ceiling|Development|Unseen|
|---|---:|---:|---:|""")
suites = [read(n + "-1") for n in names]
avg_hr = {}
for m in metrics:
    ceiling = dev["metrics"]["pooled"][m]["ceiling"]
    v = [d["metrics"]["pooled"][m]["value"] for d in suites]
    avg_hr[m] = 100 * (1 - v[-1] / ceiling)
    emit(
        f"|{m}|{ceiling}|"
        + "|".join(f"{x:.7f} ({100 * (1 - x / ceiling):.2f}%)" for x in v)
        + "|"
    )
emit("""
|Tightest regime|Development|Unseen|
|---|---:|---:|""")
for m in metrics:
    emit(
        f"|{m}|"
        + "|".join(f"{k} ({x:.2f}%)" for x, k in (margin(d, m) for d in suites))
        + "|"
    )
for item in suites:
    hrs = [entry["headroom_pct"] for entry in item["metrics"]["pooled"].values()]
    assert all(15 <= value <= 24 for value in hrs)
assert all(18 <= value <= 24 for value in avg_hr.values())
emit("""
All five pooled criteria fall in the target band on both draws. On the unseen draw the pooled wall-area limit binds more tightly than the per-regime safeguards. Even the closest wall-area safeguard on that draw has 40.54% headroom. The closest wall-area guards on development and the bright-interface regression leave 19.07% and 25.65% respectively. These individual regime margins vary with anatomy and acquisition. The 15–24% calibration applies to the five pooled losses.

## Calibration record

For transparency, the following table uses ten initial decoder draws, three draws after the polarity correction and three calibration draws with the final decoder. It computes margins against the shipped ceilings. It uses the saved unrounded losses. The independent results above are separate.

|Calibration seed|Wall Dice|Tail|Cavity area|Wall area|Motion|
|---|---:|---:|---:|---:|---:|""")
records = ["first-lock/fresh-1"] + [
    f"{folder}/hold{i}-1"
    for folder in ["second-lock", "third-lock", "fourth-lock"]
    for i in range(1, 4)
]
for key, seed_i in zip(records, words):
    rec = read(key)
    assert rec["metrics"] == read(key[:-1] + "2")["metrics"]
    assert rec["reward"] == float(seed_i != 3656117)
    emit(
        f"|{seed_i}|"
        + "|".join(
            f"{100 * (1 - x / y):.2f}%"
            for x, y in zip(values(rec), read("ceilings")["CEIL_POOLED"])
        )
        + "|"
    )
for i in range(3):
    seed_i = int(previous_seeds[i * 8 : (i + 1) * 8], 16)
    rec = read(f"before-barrier/hold{i + 1}-1")
    emit(
        f"|{seed_i} (second decoder)|"
        + "|".join(f"{100 * (1 - x / y):.2f}%" for x, y in zip(values(rec), limits))
        + "|"
    )
calibration_times = []
for i in range(3):
    seed_i = int(new_digest[i * 8 : i * 8 + 8], 16)
    first, second = [read(f"wall-review/hold{i + 1}-{k}") for k in (1, 2)]
    assert first["metrics"] == second["metrics"]
    assert first["reward"] == second["reward"] == 1
    assert all(x <= y for x, y in zip(values(first), limits))
    calibration_times.extend([first["elapsed_sec"], second["elapsed_sec"]])
    emit(
        f"|{seed_i} (final decoder)|"
        + "|".join(f"{100 * (1 - x / y):.2f}%" for x, y in zip(values(first), limits))
        + "|"
    )
for i in (1, 2):
    trial = read(f"wall-review/dev-{i}")
    assert (
        values(trial) == values(dev)
        and trial["metrics"]["regimes"] == dev["metrics"]["regimes"]
    )
    calibration_times.append(trial["elapsed_sec"])
emit(
    f"\nThe earlier four-way calibration ran alongside other containers on the shared host and took {min(calibration_times):.2f}–{max(calibration_times):.2f} seconds. Some runs exceeded 120 seconds. The development and unseen pairs above use lower concurrency. Each container has the same two-CPU limit."
)
emit("""
## Full regression on the two previously failed draws
""")
emit(
    f"Seed 3656117 scored 89/89 twice. Final R08 wall area loss was {result(regression, 'R08', 'wall_area'):.6f}. The regression runs span the last pooled wall-area tightening. All losses clear both sets of limits. Pooled losses in contract order were "
    + fmt(values(regression))
    + f". Seed 1236516302 scored 89/89 with R02 tail distance {result(bright, 'R02', 'tail_mm'):.6f} mm. Pooled losses were "
    + fmt(values(bright))
    + "."
)
emit("""
## Negative controls

The untouched workspace and separate standalone tracker leave the upstream decoder unimplemented. The static control smooths proposal-guided gradient detections independently. During control development I corrected the static control's angular projection and constrained the outer search in the strong control to avoid reusing the lumen edge. The strengthened baseline uses the same phase and confidence bank, temporal optical flow, multiscale subpixel edge posteriors, bidirectional outer contrast, a moving wall-thickness prior, a coupled periodic 96-variable solve and the same geometry protection. The two implemented controls must pass integration, causality and hard geometry before their quantitative failures count.

Entries follow the order Dice loss, tail mm, cavity area, wall area and motion mm/frame.

|Control|Reward|Cases passed|Pooled values|Pooled misses|Regimes missing ≥2|
|---|---:|---:|---|---:|---:|""")
for key in cmds:
    d = read(key)
    if values(d):
        assert all(
            f["passed"]
            for name, f in d["families"].items()
            if name[:2] in {"F0", "F1", "F2"}
        )
    fail = sum(v["value"] > v["ceiling"] for v in d["metrics"]["pooled"].values())
    nums = fmt(values(d)) if values(d) else "no decoder output"
    emit(
        f"|{key}|{d['reward']:.1f}|{d['counts']['pass']}/89|{nums}|{fail if values(d) else '—'}|{sum(n >= 2 for n in misses(d)) if values(d) else '—'}|"
    )
emit("""
|Regime|Oracle losses|Strong control losses|Control missed axes|
|---|---|---|---|""")
for code, row in strong["metrics"]["regimes"].items():
    failed = [
        m
        for m in metrics
        if any(c["name"] == code + "_" + m and not c["passed"] for c in strong["cases"])
    ]
    emit(
        f"|{code[:3]}|{fmt(dev['metrics']['regimes'][code].values())}|{fmt(row.values())}|{', '.join(failed) or 'none'}|"
    )
emit("""
## Earlier phantom as a separate regression

The old Role A grader was absent after the independent verification. I recovered its phantom source from the original authoring event log into repair/legacy.py. The private legacy-run script runs the real stream and the current geometry and scoring functions. It tests the two historical draws separately from the independent verifier. Both runs agree exactly on the losses. These acquisitions include a different noise, wall-thickness, secondary interface and motion distribution. The table uses the original development thresholds, with no change to them.

|Historical seed|Pooled losses|Pooled headroom|Regime checks passed|
|---|---|---|---:|""")
old = [0.076, 1.36, 0.0153, 0.061, 0.297]
legacy = (r / "legacy-1.log").read_text().splitlines()[:-1]
assert legacy == (r / "legacy-2.log").read_text().splitlines()[:-1]
for oldseed in (372401, 99047823):
    rows = [
        list(map(float, x.split()[2:]))
        for x in legacy
        if x.startswith(str(oldseed) + " ")
    ]
    assert len(rows) == 13
    v = rows[-1]
    ceilings = [[0.094, 1.55, 0.023, 0.077, 0.355]] * 11 + [
        [0.101, 1.74, 0.024, 0.080, 0.355]
    ]
    passed = sum(
        x <= y for row, limits in zip(rows, ceilings) for x, y in zip(row, limits)
    )
    assert passed == 60 and all(x <= y for x, y in zip(v, old))
    emit(
        f"|{oldseed}|{fmt(v)}|"
        + " / ".join(f"{100 * (1 - x / y):.2f}%" for x, y in zip(v, old))
        + f"|{passed}/60|"
    )
emit("""
The earlier acquisitions pass their historical gates, with narrower margins on some axes. They would fail the tighter independent-suite thresholds. The headroom estimate applies to the independently authored acquisition mix. Replacing that mix requires new blind calibration.

## Reproduction

Build the mandated tag from the task environment, then run repair/repeat, repair/extra, `./run oracle 1236516302 bright` and repair/controls from this private authoring tree. Save the outputs of repair/regress and repair/mechanism-run to repair/regress.log and repair/mechanism.log. Run `repair/legacy-run 372401 99047823` twice with output in repair/legacy-1.log and repair/legacy-2.log. The pairwise metric comparison and report generation use report.py. The immutable solution, renderer, verifier and contract digests are in repair/frozen.sha256. The isolated verification runs are Docker executions of tests/test.sh. No new native Harbor result or frontier-agent trial is claimed here. B-REPORT.md and B-STATUS.json preserve the earlier blind verdict for the next reviewer.
""")
(a / "A-REPORT.md").write_text("\n".join(out))
metadata = json.loads((r / "previous/A-STATUS.json").read_text())
metadata.update(
    status="ready_for_b",
    real_system_mechanisms=metadata["real_system_mechanisms"]
    + [
        "joint signed-contrast and radial gain estimation with a time-varying wall mode"
    ],
    adapter_sha256=new_digest,
    dev_seed=seeds[0],
    repaired_regression_seeds=[3656117, 1236516302],
    max_worker_rss_mib=max(rss),
    oracle_timeout_sec=600,
    max_oracle_verify_sec=max(
        read(n + "-" + str(i))["elapsed_sec"] for n in names for i in [1, 2]
    ),
    max_cgroup_memory_mib=round(
        max(peak(n + "-" + str(i)) for n in names for i in [1, 2]), 1
    ),
    strong_baseline_failed_pooled_axes=sum(
        x["value"] > x["ceiling"] for x in strong["metrics"]["pooled"].values()
    ),
    wrong_controls_failed=len(cmds),
    strong_baseline_failed_regimes=damaged,
    docker_oracle_reward=1.0,
    docker_nop_reward=0.0,
    hidden_cases=89,
    repeat_runs_per_seed=2,
    development_headroom_pct={
        k: round(float(v["headroom_pct"]), 3)
        for k, v in dev["metrics"]["pooled"].items()
    },
    held_out_seeds=seeds[1:],
    held_out_headroom_pct={k: round(x, 3) for k, x in avg_hr.items()},
)
print(metadata)
if __name__ == "__main__" and "--publish" in sys.argv:
    (a / "A-STATUS.json").write_text(json.dumps(metadata, indent=2) + "\n")
