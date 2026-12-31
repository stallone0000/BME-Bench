from pathlib import Path
import json, re

r = Path("repair")
root = r / "outputs"


def load(name):
    return json.loads((root / name / "results.json").read_text())


def log(name):
    return (root / name / "console.log").read_text()


def fmt(metrics):
    return " / ".join(f"{x:.6f}" for x in metrics)


def percent(x, cap):
    return 100 * (1 - x / cap)


def failures(d):
    return [
        sum(m[k] > v for k, v in d["regime_limits"].items())
        for m in d["regime_metrics"].values()
    ]


def headroom(d):
    return {
        k: percent(v, d["pooled_limits"][k]) for k, v in d["pooled_metrics"].items()
    }


def peak(name):
    return int(re.search("peak (\\d+)", log(name))[1]) / 2**20


def safety(d):
    return {c["name"]: c["detail"] for c in d["cases"]}


def report():
    dev = load("dev-1")
    fresh = load("fresh-1")
    orig = load("original")
    seed = int((r / "seed").read_text())
    labels = ["dev-1", "dev-2", "fresh-1", "fresh-2", "original"]
    assert (
        dev["pooled_metrics"] == orig["pooled_metrics"]
        and dev["regime_metrics"] == orig["regime_metrics"]
    )
    for suite in ["dev", "fresh"]:
        a, b = [load(suite + "-" + str(i)) for i in [1, 2]]
        for key in ["pooled_metrics", "regime_metrics", "counts", "families", "reward"]:
            assert a[key] == b[key]
    out = [(r / "design.md").read_text()]

    def add(s=""):
        out.append(s + "\n")

    add(
        f"The final code and limits were frozen before drawing {seed}. Only the master seed differs between that holdout and development seed 20260311. The two repetitions of each suite agree exactly on all pooled scores, all 60 regime scores, family counts and rewards. The original review suite used its unmodified verifier and original contract. Its scores equal the final development scores exactly."
    )
    add()
    add("## Docker verification")
    add()
    add(
        "Fresh ARM64 containers used the authorized image, no network, two CPUs, all four thread limits set to two, no GPU and 3 GiB combined memory and swap. The timing column measures verifier execution. Peak memory comes from the cgroup. Timeout factors use the 600-second cap."
    )
    add()
    add("| Run | Reward | Checks | Seconds | Peak MiB | Timeout factor |")
    add("|---|---:|---:|---:|---:|---:|")
    for n in labels:
        d = load(n)
        assert (
            d["reward"] == 1
            and d["counts"]["pass"] == 27
            and peak(n) < 3072
            and d["elapsed_sec"] < 120
        )
        add(
            f"| {n} | {d['reward']} | 27/27 | {d['elapsed_sec']:.3f} | {peak(n):.1f} | {600 / d['elapsed_sec']:.2f}× |"
        )
    add()
    add(
        "Both final suites passed all integrity and immutability checks, gave zero prefix difference and passed silent and near-rail probes. All drives and reconstructed poses met the range, sum, slew and servo bounds with zero violations. The stricter motion count requires 11 of 12 regimes. The margin for this discrete count is reported in regimes. Its continuous counterpart is the second largest motion error."
    )
    add()
    add("### Score margins")
    add()
    add(
        "Headroom is 100 × (ceiling − score) / ceiling. The pooled rows are the five competing axes. The worst rows take the maximum separately for each metric. Per-regime margins depend on which disturbance dominates in a given cohort."
    )
    add()
    add("| Lock | Metric | Maximum | Development | Margin | Holdout | Margin |")
    add("|---|---|---:|---:|---:|---:|---:|")
    calibration = json.loads((r / "calibration/fresh-1/results.json").read_text())
    assert (r / "calibration/freeze.sha256").read_text().splitlines()[:3] == (
        r / "freeze.sha256"
    ).read_text().splitlines()[:3]
    summary = []
    for lock in ["pooled", "regime", "tight"]:
        limits = (
            dev[lock + "_limits"]
            if lock != "tight"
            else {
                "hold_motion": safety(dev)["eleven_of_twelve_hold_motion_tight"][
                    "limit"
                ]
            }
        )
        for k, v in limits.items():

            def val(d):
                if lock == "pooled":
                    return d["pooled_metrics"][k]
                return sorted(x[k] for x in d["regime_metrics"].values())[
                    -2 if lock == "tight" else -1
                ]

            a, b = val(dev), val(fresh)
            observed = max(a, b, val(calibration))
            summary.append((lock, k, observed, percent(observed, v)))
            add(
                f"| {lock} | {k} | {v} | {a:.7f} | {percent(a, v):.2f}% | {b:.7f} | {percent(b, v):.2f}% |"
            )
    for d in [dev, fresh]:
        assert safety(d)["causal_prefix_and_wearer_isolation"]["prefix_max_diff"] == 0
    a, b = [
        safety(d)["eleven_of_twelve_hold_motion_tight"]["count"] for d in [dev, fresh]
    ]
    add(f"| count | stable regimes | ≥11 | {a}/12 | +{a - 11} | {b}/12 | +{b - 11} |")
    add()
    add(
        "The holdout pooled margins meet the 18–24% repair target. The regime guards vary more. The holdout alone leaves 29.04% on open/fine, 29.38% on maximum hold motion and 27.15% on the second largest motion. The calibration cohort reached 0.03247 open/fine and development reached 0.01976 motion. The following sensitivity check uses the largest error for each lock across development, calibration (479377303) and final holdout with identical controller hashes. It includes calibration data and is separate from the unseen performance above."
    )
    add()
    add("| Lock | Metric | Largest observed error | Headroom |")
    add("|---|---|---:|---:|")
    for lock, k, observed, margin in summary:
        add(f"| {lock} | {k} | {observed:.7f} | {margin:.2f}% |")
    add()
    add(
        "All five-number entries below use hold error, open/fine error, closing error, release error and hold motion in that order."
    )
    add()
    add("| Regime | Development | Holdout |")
    add("|---|---|---|")
    for k, v in dev["regime_metrics"].items():
        add(f"| {k} | {fmt(v.values())} | {fmt(fresh['regime_metrics'][k].values())} |")
    add()
    add("### Mechanical controls")
    add()
    add(
        "The starter and standalone executable leave the streaming callbacks untouched. The static control estimates flexion from two window lengths using ridge regression and a feasible drive update. The strong control uses robust reweighted nonnegative power fitting, circular placement tracking, projected refinement and smoothing with slew and budget projection. Its ridge has a positive floor for silent calibration. The additional independent baseline replays the reviewer’s full classical solution with spatial deblurring, high-pass filtering, multiscale power, live noise adaptation, nonnegative regression and servo lead compensation. All controls passed the public smoke."
    )
    add()
    add(
        "| Control | Reward | Passed | Pooled scores | Regimes failed | ≥2 axes failed | Seconds |"
    )
    add("|---|---:|---:|---|---:|---:|---:|")
    controls = [
        "nop",
        "standalone_bypass",
        "decoupled_or_static",
        "strong_competent_baseline",
        "independent_baseline",
    ]
    counts = {}
    for n in controls:
        d = load(n)
        assert (
            d["reward"] == 0 and "Interface OK" in log(n) and d["counts"]["total"] == 27
        )
        f = failures(d)
        counts[n] = sum(x >= 2 for x in f)
        add(
            f"| {n} | 0.0 | {d['counts']['pass']}/27 | {fmt(d['pooled_metrics'].values())} | {sum(x > 0 for x in f)} | {counts[n]} | {d['elapsed_sec']:.2f} |"
        )
    assert counts["strong_competent_baseline"] >= 4
    for name in controls:
        d = load(name)
        assert set(d["regime_metrics"]) == set(dev["regime_metrics"])
        assert d["pooled_limits"] == dev["pooled_limits"]
        assert d["regime_limits"] == dev["regime_limits"]
        assert safety(d)["all_48_wearers_bounds_sum_slew_servo"]["violations"] == []
    add()
    add((r / "supplement.md").read_text())
    Path("A-REPORT.md").write_text("".join(out))
    seed_spec = json.loads(Path("seed_spec.json").read_text())
    info = dict(
        status="ready_for_b",
        task_id=seed_spec["task_id"],
        subdomain=seed_spec["subdomain"],
        stack=seed_spec["stack"],
        gpu_required=False,
        repo_url=seed_spec["repo_url"],
        commit_sha=seed_spec["head_sha"],
    )
    assert all(15 <= v <= 24 for v in headroom(dev).values())
    assert all(18 <= v <= 24 for v in headroom(fresh).values())
    info.update(
        observed_max_error_headroom_pct={
            lock + "_" + k: margin for lock, k, observed, margin in summary
        },
        calibration_seed=479377303,
        wrong_controls_failed=len(controls),
        strong_baseline_failed_regimes=counts["strong_competent_baseline"],
        independent_baseline_failed_regimes=counts["independent_baseline"],
        oracle_reward=1.0,
        original_verifier_reward=1.0,
        total_hidden_cases=27,
        dev_seed=20260311,
        unseen_seed=seed,
        repeats_per_suite=2,
        dev_headroom_pct=headroom(dev),
        unseen_headroom_pct=headroom(fresh),
        max_oracle_verify_sec=max(load(n)["elapsed_sec"] for n in labels),
        peak_mib=max(peak(n) for n in labels),
        real_system_mechanisms=[
            "16-bit bracelet acquisition and stateful harmonic filtering",
            "circular spatial stencil and 360-sample RMS",
            "adaptive motor field estimation and fractional placement tracking",
            "live contact, noise, gain and non-target activity estimation",
            "proportional drives with slew, shared budget and causal servo",
        ],
    )
    Path("A-STATUS.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    report()
