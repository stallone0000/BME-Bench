import json
import hashlib
from pathlib import Path
import report

a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
seed = json.loads((a / "seed_spec.json").read_text())
assert (
    int(hashlib.sha256((a / "repair/area-pilot.md").read_bytes()).hexdigest()[:7], 16)
    == 214063782
)
assert (
    int(
        hashlib.sha256((t / "environment/CONTRACT.md").read_bytes()).hexdigest()[:7], 16
    )
    == 121903514
)
assert len({report.summary[n]["prediction_sha256"] for n in report.oracle}) == 3
for n in report.oracle:
    s = report.summary[n]
    assert s["elapsed_sec"] <= 120
    assert report.resources[n][0] <= 150
    assert s["combined_peak_rss_mib"] <= 3072
    assert report.data[n]["counts"]["pass"] == 109
for key in ["prediction_sha256", "regime_means", "pooled"]:
    for d in [a / "results", a / "results/locked"]:
        rows = [
            json.loads((d / f"fresh{i}.json").read_text())["summary"] for i in [1, 2]
        ]
        assert rows[0][key] == rows[1][key]
        assert rows[0][key] != report.summary["fresh1"][key]
s = {k: seed[k] for k in ["task_id", "subdomain", "stack", "repo_url"]}
out = dict(
    status="ready_for_b",
    **s,
    gpu_required=False,
    commit_sha=seed["head_sha"],
    real_system_mechanisms=[
        "segmented cine MR shot synchronization and robust complex reconstruction",
        "temporal subspace denoising and curved multi-slice motion estimation",
        "projected terminal score compensation and recursive conditional latent diffusion",
        "cyclic temporal, spatial edge and blood morphology evaluation",
    ],
    wrong_controls_failed=len(report.controls),
    strong_baseline_failed_regimes=sum(bool(v) for v in report.fail.values()),
    strong_baseline_multi_axis_failed_regimes=sum(
        len(v) >= 2 for v in report.fail.values()
    ),
    docker_oracle_reward=1.0,
    docker_nop_reward=0.0,
    total_hidden_cases=109,
    oracle_verify_sec_max=max(report.summary[n]["elapsed_sec"] for n in report.oracle),
    peak_rss_mib_max=max(
        report.summary[n]["combined_peak_rss_mib"] for n in report.oracle
    ),
)
(a / "A-STATUS.json").write_text(json.dumps(out, indent=2) + "\n")
