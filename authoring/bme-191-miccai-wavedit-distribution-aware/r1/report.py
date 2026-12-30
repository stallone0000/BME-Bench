"""Recheck the frozen evidence before creating the private Round 1 report."""

from pathlib import Path
import ast, json, re, subprocess

a = Path(__file__).resolve().parent
root = a.parents[1]
t = root / "tasks" / a.name
r = a / "records/r1"
subprocess.run(["sha256sum", "-c", r / "frozen.sha256"], cwd=t, check=True)
devcode = (t / "tests/verify_suite.py").read_text()
fresh = (a / "r1/fresh.py").read_text()
assert devcode.replace("(9012, 5721)", (a / "r1/fresh.seeds").read_text().strip()) == fresh
limits = next(
    ast.literal_eval(n.value)
    for n in ast.parse(devcode).body
    if isinstance(n, ast.Assign) and n.targets[0].id == "LIMITS"
)
for k, cs in limits.items():
    row = next(
        l
        for l in (t / "environment/CONTRACT.md").read_text().splitlines()
        if l.lower().startswith("| " + k + " ")
    )
    assert list(map(float, row.split("|")[2:6])) == cs
names = list(limits)[:-1]


def read(name):
    j = json.loads((r / (name + ".json")).read_text())
    log = (r / (name + ".log")).read_text()
    assert f"reward={j['reward']}" in log
    return j


def archived_results(p):
    data = json.loads(p.read_text())
    del data["elapsed_sec"]
    for c in data["cases"]:
        c["detail"].pop("peak_rss_mib", None)
    assert data["reward"] == 1 and data["counts"]["pass"] == 22
    return data


archive = next(
    (root / "synth/harbor-jobs/bme-sol-bme-191-miccai-wavedit-d-r0-a1-1798611664").glob(
        "*/verifier/results.json"
    )
)
assert archived_results(archive) == archived_results(r / "replay.json")


def locks(j):
    return {c["family"]: c["detail"] for c in j["cases"] if c["name"] in ("worst_preview", "mean")}


def previews(j):
    return [c["detail"] for c in j["cases"] if c["name"].startswith("subject_")]


def rm_resource(j):
    return [c for c in j["cases"] if c["name"] != "peak_rss"]


runs = {}
for suite in ["dev", "fresh"]:
    for i in (1, 2):
        key = f"oracle-{suite}-{i}"
        j = read(key)
        assert j["reward"] == 1 and j["counts"]["pass"] == 46 and j["elapsed_sec"] < 135
        assert len(previews(j)) == 36 and all(c["calls"] == 32 for c in previews(j))
        assert j["cases"][-2]["detail"]["max_error"] == 0
        runs[key] = j
    assert rm_resource(runs["oracle-" + suite + "-1"]) == rm_resource(
        runs["oracle-" + suite + "-2"]
    )
dev, hold = [locks(runs["oracle-" + s + "-1"]) for s in ["dev", "fresh"]]
ctrl = {
    mode: read(mode + "-dev-1")
    for mode in [
        "r0_winner",
        "adapted_winner",
        "strong_competent_baseline",
        "decoupled_or_static",
        "standalone_bypass",
        "nop",
    ]
}
for mode, j in ctrl.items():
    assert j["reward"] == 0
    if mode in ("nop", "standalone_bypass"):
        assert "Expected edits" in j["cases"][0]["detail"]["reason"]
    else:
        assert all(not j["families"][k]["passed"] for k in names)
        assert all(c["calls"] == 32 for c in previews(j))
        if mode == "r0_winner":
            assert len(previews(j)) == 12 and all(
                c["parity_residual"] > 1e-9 and c["memory_range"][1] > 1 for c in previews(j)
            )
        else:
            assert len(previews(j)) == 36 and j["counts"]["pass"] == 39
strong = locks(ctrl["strong_competent_baseline"])
for name in names:
    assert all(strong[name]["headroom_pct"][x] < 0 for x in ("detail", "memory"))
margins = []
rows = []
for name in ["pooled"] + names:
    for axis, ceiling in zip(dev[name]["errors"], limits[name]):
        vals = [x[name]["errors"][axis] for x in (dev, hold, strong)]
        d, h = [100 * (1 - v / ceiling) for v in vals[:2]]
        assert 15 <= d <= 24 and 15 <= h <= 24
        margins.extend([d, h])
        rows.append(
            f"| {name} | {axis} | {ceiling:.3g} | {vals[0]:.6g} | {d:.2f}% | {vals[1]:.6g} | {h:.2f}% | {vals[2]:.6g} |"
        )
assert len(rows) == 28
slow = max(j["elapsed_sec"] for j in runs.values())
p = []


def add(line=""):
    p.append(line)


add("""# Round 1 engineering and discrimination report

## Scope

The Round 0 Role B report was read in full. The archived verifier allowed substantial margin, particularly on accumulated risk. The winning method could spend its entire budget on one diagonal Gaussian contraction with a fitted mixture correction. The prior task and reports remain archived. This report covers the new Role A Docker checks. Independent Role B and Harbor audits remain separate.

This is a single conditional synthesis task on synthetic registered T1 phantoms. The authorized imaging image runs the small CPU path, two cores and zero GPUs. See PROVENANCE.md for source boundaries. The driver performs real Haar analysis, energy augmentation, heteroscedastic scoring and signed inverse reconstruction. The mode head and progressive acquisition protocol are local engineering extensions. No trained checkpoint, patient data or clinical validation is implied.

Each subject has three irreversible commits. New Cartesian phase encodes constrain successively larger subspaces. Previous synthesis errors and confidence change the next atlas. The native wavelet risk memory also changes the velocity inside each preview. The evaluator advances separate candidate and reference streams and releases only the present data through a tensor pipe. Each preview has its own cap of 32 calls. Changing the candidate cannot change the dense targets. There is one dummy smoke fixture and no test workload in the image.

The main process checks source digests and owns the service, input generation, dense targets and scoring. The worker checks objective accuracy, source entry points, strided inputs, finiteness, immutability and thread count. Acquired parity consistency and free-mode displacement are checked after reconstruction and at the monitor time. An invalid commit stops that study. A repeated initial preview after other studies checks independence. This functional separation assumes compliance with the rules for evaluator access. It is not a security boundary against a malicious root user.

## Numerical checks

The oracle works in half-FOV sum/difference coordinates, enforces the measured path, and integrates the standardized free-mode displacement with a local polynomial and the exact Gaussian Jacobian factor. The memory predictor retains its exponential decay. Deferred corrections use later samples within the same preview. Terminal memory uses the interpolated velocity with a separate convolution quadrature. The monitor, image and memory share all 32 service calls.

The independent state integrator in tests/reference.py uses the 12-stage eighth-order DOP853 formula on the original folded coefficient and native memory equations, with 14 steps before the monitor and 18 after it. A 768 versus 384 evaluation refinement across 18 sequential previews gave peak changes of 4.69e-11, 4.68e-9, 4.28e-10 and 2.28e-9 or less in intensity, detail, monitor and memory. See records/r1/refine.log. The worst relative discrepancy was below 0.2% of the matching regime ceiling.

The rectangular FFT check in records/r1/physics.log recovered all four parity projections to 1.84e-15 or better. Perturbing memory and removing depth coupling separately changed the velocity by RMS 0.00505 and 0.0784. Resetting previous memory changed the next atlas by RMS 0.00986.

## Calibration and deterministic runs

Two studies per regime give 36 previews. Base development seeds 9012 and 5721 and calibration pilots 4886 and 67188 used a distinct offset for each regime. The final seed pair 941913156 and 2639599577 was drawn independently after freezing the task files and limits. Only the seed line differs in r1/fresh.py. Each suite ran twice in fresh containers. Corresponding results, including all per-preview errors, calls and hard constraints, agree exactly except for resource measurements. Interleaved replay error was zero. The time limit is 600 seconds with a 540 second inner watchdog.

| Run | Passed | Reward | Seconds | Timeout multiple | RSS sum MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
for key, j in runs.items():
    elapsed = j["elapsed_sec"]
    peak = int(re.search(r"peak_bytes=(\d+)", (r / (key + ".log")).read_text())[1]) / 2**20
    rss = j["cases"][-1]["detail"]["combined_mib"]
    add(f"| {key} | 46/46 | 1.0 | {elapsed:.3f} | {600/elapsed:.2f}× | {rss:.1f} | {peak:.1f} |")
add(f"""
Headroom is 100 × (1 − error / ceiling). It ranges from {min(margins):.2f}% to {max(margins):.2f}% across all 28 continuous locks on both suites. The pooled measurement is the mean over 36 previews. Every other row uses the largest of six preview errors in that regime. Calls, equality checks and physical invariants are hard constraints.

| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin | Strong control |
|---|---|---:|---:|---:|---:|---:|---:|""")
p.extend(rows)
add("""
## Controls

All six are under a-controls. Every installer ran against the frozen development task. The JSON files and corresponding Docker logs in records/r1 use the suffix -dev-1. The last four columns are pooled errors.

| Control | Reward | Passed | Failed regimes | Intensity | Detail | Monitor | Memory |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for key, j in ctrl.items():
    vals = locks(j).get("pooled", {}).get("errors", {})
    values = " | ".join(f"{x:.5g}" for x in vals.values()) if vals else "— | — | — | —"
    num = "6/6" if len(previews(j)) else "preflight"
    add(f"| {key} | 0.0 | {j['counts']['pass']}/{j['counts']['total']} | {num} | {values} |")
add("""
The archived winner was recovered from the logged objective heredoc, full sampler snapshot, final scripted edit and final two-hunk patch. Its source hashes and recovery details are in a-controls/r0_winner/README.md. Against the Round 0 workspace the recovered files scored 1.0 on all 22 archived checks. The archived and replayed JSON match after removing time and peak RSS. On Round 1 the unchanged pair compiled, passed preflight and replay, and used 32 valid queries on every first preview. All 12 initial commits violated both measured-line consistency and memory bounds. Peak measured residuals ranged from 4.88e-5 to 4.38e-2 against 1e-9.

The adapted winner retains that solver's clock, prediction and deferred state integration. It enforces exact measured modes, uses native risk feedback with exponential prediction and a linear forcing correction, and returns terminal memory. The strong baseline uses a normalized fourth-order Adams predictor and corrector with a log time grid, exact monitor node, exponential memory quadrature and 32 evaluations. It fails detail and memory in every regime. The static control runs the oracle with zero feedback at query time and still estimates terminal memory. All three complete all physical checks. The standalone solver implements the strong method with separate two-tap transforms and agrees to 1e-15 on the operator check. It leaves the required modules untouched and fails preflight, as does the unchanged starter.

## Reproduction

Build environment with the tag bmebench-a-bme-191-miccai-wavedit-distribution-aware:r1. Run run.sh with mode, suite (dev or fresh) and repetition number. The wrapper uses automatic removal, a named-container cleanup trap, no network, 3 GiB memory, two CPUs and all four requested thread variables set to two. The frozen manifest is records/r1/frozen.sha256. Run audit.py and report.py from the private authoring directory to check source anonymity, threshold agreement, replay equality, controls, timing, headroom and determinism. The task uses the original license verbatim outside the image. No external trial was submitted.
""")
(a / "A-REPORT.md").write_text("\n".join(p))
print("verified", len(margins), "margins", min(margins), max(margins), "slowest", slow)
status = json.loads((a / "r1/prior/A-STATUS.json").read_text())
status.update(
    status="ready_for_b",
    round=1,
    wrong_controls_failed=len(ctrl),
    strong_baseline_failed_regimes=6,
    regimes=6,
    studies=12,
    previews=36,
    axes=4,
    real_system_mechanisms=[
        "3D Haar conditional flow synthesis on registered T1 phantoms",
        "three irreversible partial Cartesian acquisitions with exact line parity consistency",
        "spatial uncertainty memory with velocity feedback and cross-slice coupling",
        "closed-loop atlas conditioning and 32 shared field evaluations per preview",
    ],
    controls={mode: j["reward"] for mode, j in ctrl.items()},
    archived_r0_reward=1.0,
    oracle={
        k: dict(reward=j["reward"], seconds=j["elapsed_sec"], checks=j["counts"]["pass"])
        for k, j in runs.items()
    },
    headroom_pct=[round(min(margins), 4), round(max(margins), 4)],
    runtime_headroom=round(600 / slow, 3),
    deterministic_replay=True,
    platform="linux/arm64",
    verification="Role A Docker",
    records="records/r1",
)
(a / "A-STATUS.json").write_text(json.dumps(status, indent=2) + "\n")
