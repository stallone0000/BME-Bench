"""Generate the private Role A handoff from verified results."""
import json
from verify_evidence import *

check_old()
check_public()
check_runs()
blind_info=check_blind()
evidence=json.loads((here/"evidence.json").read_text())
author=here.parent
names = ["dev","repeat","validation","blind","r0_winner","strong_competent_baseline",
         "decoupled_or_static","standalone_bypass","nop"]
runs = {k:read(k) for k in names}
dev,valid = runs["dev"],runs["validation"]
n = sum(d["details"]["motion"]["sequences"] for d in deployments(dev))
pos = [runs[k] for k in names[:4]]
blind=runs['blind']
blind_margins=[v for pair in blind_info['margins'].values() for v in pair]
limits=performance(dev)
headers=["Overlap","Boundary and volume","Cumulative occupancy","Pathology EPE (mm)","Log volume change","Unseen HU RMSE"]
audit=[]
for key,label in zip(limits,headers):
    for col,limit in [("pooled","pooled_limit"),("maximum","regime_limit")]:
        metric=limits[key]
        target=metric[limit]
        a=metric[col]
        b=performance(valid)[key][col]
        c=performance(blind)[key][col]
        audit.append(f"| {label} | {col} | {target:g} | {a:.6f} | {100*(1-a/target):.2f}% | {b:.6f} | {100*(1-b/target):.2f}% | {c:.6f} | {100*(1-c/target):.2f}% |")
matrix=[]
for name,r in runs.items():
    score=performance(r)
    vals=[f"{d['pooled']:.5f}" if d['pooled'] is not None else "—" for d in score.values()]
    count=r["counts"]
    nd=sum(c["passed"] for c in deployments(r))
    matrix.append(f"| {name} | {r['reward']:.1f} | {count['pass']}/{count['total']} | {nd}/6 | {r['elapsed_sec']:.2f} | "+" | ".join(vals)+" |")
det = by_id(dev)["determinism_repeat_run_bit_exact"]["details"]
maxrss=max(by_id(r)["resource_peak_ram_budget"]["details"]["peak_ram_gib"] for r in pos)
mindet=min(c["details"]["motion"]["min_jacobian"] for r in pos for c in deployments(r))
maxbytes=max(c["details"]["motion"]["state_bytes"] for r in pos for c in deployments(r))
factor=min(timeout/r["elapsed_sec"] for r in pos)
margins=[m for name in names[:3] for pair in evidence[name]["margins"].values() for m in pair]
reasons=[]
for name in names[4:]:
    for c in deployments(runs[name]):
        d=c["details"]
        failed=list(d.get("violations",[]))
        failed += [k for k in ["encrypted","rounds","quarantine","recovery","fingerprint","checkpoint_link"] if k in d and not d[k]]
        if d.get("privacy_violations"): failed.append("privacy")
        if d.get("error"): failed.append(re.sub(r"/tmp/[^ ]+/train_raw/", "train_raw/", d["error"])[:160].replace("|","/").replace("\n"," "))
        reasons.append(f"| {name} | {c['id']} | {', '.join(failed) or 'Pass'} |")
report=f"""# Role A report for Round 1

## Disposition

Ready for independent Role B review of `{author.name}` on linux/arm64. The oracle passed both dev runs and both prospective cohorts, including a post-freeze test with two further enrollment waves. All five negative controls scored zero. The smallest and largest margins among the twelve cost limits across development and prospective calibration runs were {min(margins):.2f}% and {max(margins):.2f}%. Minimum measured runtime headroom was {factor:.2f}×.

## What changed

The platform keeps its immutable local backend and real NIfTI ingestion, round −2 pooling, shared initialization, encrypted training exchanges, stale and offline updates, FedDC, persisted crash recovery, export and the three clinical scenarios. The upstream paths and pinned sources remain recorded in PROVENANCE.md. The new respiratory deployment is a benchmark extension to that platform. It uses synthetic scaled CT phantoms. These scores and physical tolerances are engineering checks and do not establish clinical performance.

Six compound networks recombine the scanner, annotation, rare pathology and failure modes of the earlier fourteen profiles. They cover anisotropic scanner shift, high-noise class-asymmetric corruption, missing PE with a single labeled site, ingestion hazards with fragmented annotations and lag, corrupted labels during FedDC recovery, and simultaneous outages with stale rejoin and crash. The low-dose network has two enrollments to reduce sensitivity to a few PE examples. There are {n} test patients and {9*n} irreversible phase commitments per dev run, plus independent callback replays. Prospective validation uses twice the enrollment and the same thresholds.

The verifier withholds test labels during inference. It audits a separately injected backend, checks native labels and affine, and requires direct replay of every held-out FL_leave_out mask in both scenarios from the exported checkpoint. Independent MONAI evaluation measures overlap, surface agreement, physical boundary distance and volume loss. The current-to-reference pull field transports committed masks through nine sparse respiratory phases and determines the CT reconstruction, local expansion, endpoint error and accumulated class occupancy. Paired points link neighboring phases. Some acquisitions have no image planes. The six independent costs each have pooled and worst-network limits. Clinical ranks remain a required unit contract and an independently recomputed diagnostic. Rank is excluded from cost gates to remove incentives to degrade competing methods.

A separate process with single-threaded BLAS forks a fresh callback for each input packet. It transmits numeric arrays and at most 4096 bytes of state. The caller commits and scores the result before generating the next packet. Read-only inputs, exact restart replays, bounded finite fields and positive discrete Jacobians apply across the entire lattice. The smallest positive-run determinant was {mindet:.6f}. Largest restart was {maxbytes} bytes. This enforces causal delivery and process-local restart semantics. The same-container harness assumes compliant use of the operating system and cannot prevent malicious OS-level interference.

## Reference and counterexamples

The reference uses native-grid physical features, a bilateral posterior-fluid prior, class-specific robust federation with partial-label losses and local specialization. On each phase it composes robust interval landmark estimates and fits the sparse CT with nuisance gain and shading. Regularized nonrigid updates carry the running map through gaps. The three motion costs and the cumulative occupancy all use this one field.

Round 0 trial `iD92ZVm` was reconstructed from its recorded edits. See `a-controls/r0_winner/README.md`. The archived Docker replay passed 28/28. Every case matched the successful Harbor verifier JSON after dropping timing and peak memory. The archived environment and verifier are unchanged. The same installer runs the new starter, whose additional deployment callback defaults to breath hold. Checkpoint linking and encrypted federation succeed. The six networks fail on measured motion and occupancy. The replay passed both static cost limits. Its pooled pathology endpoint error was {performance(runs["r0_winner"])["epe"]["pooled"]:.5f} mm against the 0.0875 mm ceiling.

The strong control receives the full improved static oracle, carries robust nonlinear landmark state and corrects translation by robust image alignment with an independent scanner fit. The decoupled control performs the full nonlinear image fit frame by frame using a breath-hold prior for interval displacements. The bypass pools training cases centrally, exports a trained model and runs the respiratory solution. The empty control installs no changes.

| Run | Reward | Checks | Networks passed | Seconds | Overlap | Safety | Occupancy | EPE | Log J | HU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(matrix)}

## Cost margins

All twelve comparisons use raw, unrounded error costs. Margin is `100 × (1 − cost / limit)`. The worst-network value is the maximum across all six networks. Limits on the measured costs are distinct from exact conformance checks, privacy caps, orientation constraints and runtime or memory budgets.

| Cost | Aggregation | Limit | Dev | Margin | Prospective calibration | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(audit)}

Two prospective pilots (761039 and 31057) highlighted sensitivity to the number of held-out readings per patient and small enrollment. They were used for calibration. The final contract assigns each patient-class one vote split between the two readings of each held-out scan. It retains the full physical FN penalties before normalization. We increased validation enrollment to estimate each of the six network means over more subjects. No patient or network was selected by outcome. The prospective calibration run (offset {valid['seed_offset']}) contains two new, independent waves at every site, 244 previously unseen CTs and 2196 phase commitments. The model, cohort seeds, scoring functions and all six pooled limits were frozen before drawing these subjects. The model passed all 20 checks on first exposure. The per-network ceilings for overlap, boundary and volume, occupancy and endpoint error were then calibrated against the two measured populations to meet the requested margin band. Both cohorts were rerun with those same final limits. Thus the prospective cohort was unseen by the model and informed the final numerical ceilings. See `a-controls/pilots/locked_model/` for first-exposure results. The audit compares every cost and phase hash before and after calibration. This tests prospective deployment of the same federation. It does not estimate variability across retrained networks with different training cohorts. Earlier development experiments used regenerated training cohorts and identified sensitivity to incomplete labels. Calibration runs are kept separate from the frozen evidence.

After freezing the complete task and checking the original matrix, we ran an additional blind deployment at offset 161803. This draws another 244 synthetic CTs and independent respiratory acquisitions. The task inputs, population rules and thresholds were unchanged throughout this test. It scored {blind["reward"]:.1f} in {blind["elapsed_sec"]:.2f} seconds. The blind margins ranged from {min(blind_margins):.2f}% to {max(blind_margins):.2f}%. See `a-controls/blind_evidence.json` for all twelve measurements.

Both dev runs reproduce the full clinical metrics, ranks, phase hashes and costs exactly. The internal repeat compares {det['checked_masks']} masks with {det['mismatches']} mismatches. The maximum measured positive-run RSS budget consumption was {maxrss:.4f} GiB. The CPU-only verification budget increased from 720 to {timeout:g} seconds to include isolated respiratory processing and full export replay under shared host load. The slowest positive run has {factor:.2f}× headroom under the current budget and {factor*720/timeout:.2f}× under the earlier budget. Each reported time comes from a complete verification inside a two-CPU, 4 GiB, offline Docker container. Oracle installation consists of local source writes. Agent timeout remains 3600 seconds.

## Deployment failure details

| Control | Network | Violations or candidate exception |
|---|---|---|
{chr(10).join(reasons)}

## Reproduction and review

From `a-controls/`, `bash reproduce_all.sh` rebuilds the tagged ARM64 task, executes the archived winner, the minimal smoke, the four positive runs and the five controls, checks evidence and removes the image. `python3 -B verify_evidence.py` checks retained evidence without Docker. The logs are in `results/<run>/` with exact machine-readable costs and diagnostics under `verifier/results.json`. The public manifest is in PUBLIC-HANDOFF.md. The task-side tests are the executable Role A candidate verifier for independent review. The earlier B and C documents describe Round 0. The repaired JSON scalar conversion and ensemble membership behavior remain in place.
"""
(author/"A-REPORT.md").write_text(report)
status=dict(status="ready_for_b",round=1,task_id=author.name,subdomain="T11_BHI",stack="neuro-signal",
    gpu_required=False,platform="linux/arm64",commit_sha="0e968a059c4d4087ba6557bc528ee18b843acd4d",
    repo_url="https://github.com/kaapana/kaapana",wrong_controls_failed=5,
    strong_baseline_failed_regimes=len(evidence["strong_competent_baseline"]["failed"]),
    winner_archive=1.0, rewards={**{k:v["reward"] for k,v in evidence.items()},"blind":blind["reward"]},
    blind_offset=blind["seed_offset"],blind_reward=blind["reward"],
    blind_headroom_percent=[min(blind_margins),max(blind_margins)],
    blind_evidence="a-controls/blind_evidence.json",
    validation_offset=valid["seed_offset"],regimes=6,phase_commits=9*n,validation_phase_commits=18*n,
    headroom_percent=[min(margins),max(margins)],minimum_runtime_factor=factor,
    real_system_mechanisms=["Encrypted site workflows and crash recovery","Physical native CT segmentation",
    "Causal sparse respiratory tracking","Positive Jacobian and committed occupancy"],
    evidence="a-controls/evidence.json")
(author/"A-STATUS.json").write_text(json.dumps(status,indent=2)+"\n")
