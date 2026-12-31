from pathlib import Path
import json,sys,re
from analyze import read,rows
from verify_evidence import controls,trials,axes,pooled,regime,extra,locked,independent
a=Path(__file__).resolve().parent.parent
r=json.loads(Path('evidence.json').read_text())['runs']
d,v,b=r['dev1'],r['freshA'],r['blindA']
margins=[val for x in (d,v,b,r[extra],r[locked],r[independent]) for z in x['margins'] for val in z.values()]
seconds=max(r[n]['seconds'] for n in trials)
peak=max(r[n]['peak_mib'] for n in trials)
status=json.loads((a/'r1/A-STATUS.json').read_text())
del status['r0_winner_reward']
status['real_system_mechanisms'][-1:]=['Distinct electrical failure and local optical shadow on a shared contact array','Shot-specific exposure integration, motion, gain, drift and missing observations']
status.update(status='ready_for_b',round=2,axes=axes,r1_winner_reward=r['r1_winner']['reward'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=r['strong_competent_baseline']['failed_regimes'],oracle_runs={k:r[k]['reward'] for k in trials},development_seed=d['seed'],validation_seed=v['seed'],blind_seed=b['seed'],calibration_seed=r[extra]['seed'],validation_seeds=[r[i]["seed"] for i in ("freshA","blindA",extra,locked,independent)],evidence='r2/evidence.json',min_runtime_factor=round(600/seconds,3),headroom_pct=[round(x,4) for x in (min(margins),max(margins))],max_verifier_sec=seconds,max_peak_mib=round(peak,3))
summary=f"""# Role A Round 2 | Focal pacing under moving, time-integrating optics

## What changed

The previous winner jointly fitted asymmetric contact shapes and shot-specific calibration, searched for a single anomalous amplitude, and integrated over camera uncertainty. Its model assumes that the same translation applies to all three instantaneous frames of a shot. The interface, number of shots and submitted files remain unchanged. No format change or missing argument can explain the rejection.

The new experiment places two distinct events on the same four-shot array. One shot loses electrical drive. On a different shot, a contact casts a tissue-registered shadow on the fluorescence signal. Even the residual activation under that contact is attenuated. Either event can make the same site appear weaker. Only electrical loss changes the physical voltage trajectory. The imager moves during readout and can change shutter mode between shots. Its first integrated frame contains a contribution from the registered pre-stimulus state. The unknown exposure fraction competes with impulse strength, local attenuation, spatial gain and blur. Eight regimes vary these effects, the frequency of a shadow at the failed site, missing pixels, artifacts, tissue state and diffusion anisotropy.

The contrast metrics score missed electrical loss, false change over all three electrically intact shots including the shadowed shot, and variation within the quiet pair. They all use the true quiet pair to define a reference. Core and Spill score the high-dose cells and the low-dose surround. Late measures the unobserved seven-step voltage. All 48 regime and six pooled accuracy comparisons are mandatory. Correctness of transfer, numerical conservation and stability are separate hard gates.

## Provenance and scope

The local checkout matches commit `{status['commit_sha']}`. See `PROVENANCE.md` for the source map and modifications. The packed Boost tree visitor in `include/poly_utils.h`, injection in `include/utils.h`, and the 2D ionic and recovery update in `examples/monodomain_DG2D.cc` anchor the executed path. The serial Q1 discontinuous Galerkin sheet uses consistent mass, anisotropic symmetric interior penalty diffusion and no exterior flux. Predictions drive a two-level PCG replay using the submitted transfer, inherited coarse matrix, Cholesky solve and symmetric polynomial smoothing. Clean trajectories use an independent sparse direct solve. The electrical and optical faults and acceptance budgets are synthetic phantom extensions. They make no patient safety or parallel scaling claims.

The private estimator fits a shared array using robust joint nonlinear least squares. It uses the supplied reaction and diffusion operators, approximate tangent propagation, subcell camera motion and exposure sensitivities, local attenuation variables, and adaptive coupling of the intact amplitudes. It initially permits multiple attenuations and later concentrates the attenuation on the strongest candidate. If two fitted centers are implausibly close, it realigns the residuals, merges the split estimate and refits that quartet with a candidate at a distant residual peak. This is an approximate estimator. Individual weak contacts and event assignments can be wrong. It receives no truth, regime labels, random seeds or scoring information.

## Reproduction of the old submission

The archived workspace had no source snapshot. `a-controls/r1_winner/restore.py` reconstructs both files from the successful edits, including the order of overlapping shell commands. An initial completion-order replay passed but had a small score discrepancy. Replaying in start order restored the correct offset prior. `r2/compare_archive.py` checks the original Harbor results against `r2/archive.log`. All 71 archived checks passed with reward 1.0. The maximum absolute discrepancy over 54 unrounded accuracy values was zero. `r2/verify_evidence.py` checks both source hashes against the Round 2 run, which passed interface, determinism and all physical replays and scored **0.0**. The winner failed {r['r1_winner']['failed_regimes']}/8 regimes and {len(r['r1_winner']['failed_pool'])}/6 pooled gates. See `r2/r1_winner.log` for the complete run.

## Oracle evidence

Every run uses a disposable offline ARM64 container with two CPUs, the four requested two-thread settings and a 3 GiB memory cgroup. The public smoke is blank. `r2/smoke.log` also records private quadrature, symmetry, mass, native reaction and camera tests, explicit contrast fixtures and independent scalar score checks. The dense optical forward calculation agreed below 1e-13 and the largest finite-difference sensitivity discrepancy was 1.07e-7 or less. The task config parsed in Harbor. `review.py` checks source syntax, anonymity and exact agreement of both sets of limits and writes the public manifest.

"""
summary+=Path('calibration.md').read_text()
summary+=f"""
Full verification includes compilation, generation, inference, repeatability and seven replay steps on each of 1,536 shots. Both repeated panels produced byte-identical predictions, with different digests between seeds. All five fresh panels were drawn after the last oracle change. The table below reports final margins for each distinct panel. The runner’s `tune-<integer>` argument passes an explicit seed to this same verifier. Worst measured runtime was {seconds:.2f} s of 600 s ({600/seconds:.2f}×). Maximum observed cgroup peak was {peak:.1f} MiB.

| Run | Seed | Checks | Reward | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|
"""
for name in trials:
    x=r[name]
    summary+=f"| {name} | {x['seed']} | {x['passed']}/71 | {x['reward']} | {x['seconds']:.2f} | {x['peak_mib']:.1f} |\n"
summary+="""\nHeadroom is 100 × (1 − observed / cap). The regime statistic is the largest of the eight means for that metric. The verifier compares all means without rounding.

| Scope | Metric | Cap | Dev | Fresh 1 | Fresh 2 | Fresh 3 | Fresh 4 | Fresh 5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""
for i,(scope,limits) in enumerate([('pooled',pooled),('worst',regime)]):
    for k in axes:
        cells=' | '.join(f"{x[scope][k]:.7f} ({x['margins'][i][k]:.2f}%)" for x in (d,v,b,r[extra],r[locked],r[independent]))
        summary+=f"| {scope} | {k} | {limits[k]} | {cells} |\n"
summary+="""\n## Docker controls

The table reports pooled errors and counts regimes that failed at least one accuracy ceiling. A dash indicates that the transfer gate precluded scoring.

| Submission | Reward | Failed regimes | Core | Spill | Loss | Intact | Late | Quiet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for n in controls:
    x=r[n]
    vals=' | '.join(f"{x['pooled'][k]:.6f}" if 'pooled' in x else '—' for k in axes)
    summary+=f"| `{n}` | {x['reward']} | {x.get('failed_regimes','—')} | {vals} |\n"
summary+="""
* Both nonlinear baselines use the initial joint fit without the final estimator’s extra contact recovery pass. The strong baseline fits moving optics, sensitivity, localized attenuation, shared shape and sparse amplitude changes with a common nominal exposure halfway between the two shutter modes. It resolves the optical shadow separately from loss.
* The shared geometry baseline estimates exposure separately for each shot and fits the shadow. It leaves the shot amplitudes unconstrained across repeats, with the individual amplitude priors retained.
* The static estimator uses the correct injection and normalized masked smoothing of first-frame changes.
* The standalone submission returns the same dose bytes as the oracle while leaving transfer untouched. The verifier rejects it on Q1 reproduction. The untouched starter also fails the estimator interface.

## Private reproduction

Build the tag `bmebench-a-bme-253-cmame-an-agglomeration-based-multi:r2` from the task environment. From the authoring directory use `bash r2/check_archive.sh`, `bash r2/smoke.sh`, and `./r2/fast.sh dev1 dev2 freshA freshB blindA tune-2761127434 tune-1418725165 tune-1634109787 devConfirm freshConfirm finalConfirm r1_winner strong_competent_baseline shared_geometry decoupled_or_static standalone_bypass nop`. The `run.sh` wrapper also works without the local processor affinity setting. Inside `r2` run `bash rescore.sh`, `python3 compare_archive.py` and `python3 verify_evidence.py`. The manifest `freeze.sha256` covers the entire final task. The run logs contain full precision results, prediction digests, replay diagnostics and cgroup peaks. Each private control also has its own Docker log.

The evidence covers the recorded inputs and implementations. A new blind frontier-model trial and independent Role B verification are still pending.
"""
(a/'A-REPORT.md').write_text(summary)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
