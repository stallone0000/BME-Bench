"""Create the private handoff from checked results."""
import json,sys,statistics
from pathlib import Path
r=Path(__file__).resolve().parent
a=r.parent
f=r/sys.argv[1]
e=json.loads((f/'evidence.json').read_text())
runs=e['runs']
lim=e['limits']
controls={k:v for k,v in runs.items() if v['reward']==0}
oracle={k:v for k,v in runs.items() if v['reward']==1}
margins=[v for run in oracle.values() for row in run['margins'].values() for v in row.values()]
def runtime(run):
    s=run['summary']
    return min(510/s['worker_wall_sec'],560/s['grader_wall_sec'])
factor=min(map(runtime,oracle.values()))
rss=max(run['summary']['total_rss_mib'] for run in oracle.values())
status=json.loads((r/'previous/A-STATUS.json').read_text())
status.update(round=2,status='ready_for_b',wrong_controls_failed=len(controls),
 control_rewards={name:x['reward'] for name,x in controls.items()},
 oracle_rewards={name:x['reward'] for name,x in oracle.items()},
 dev_seed=e['dev_seed'],validation_seed=e['validation_seed'],
 margin_percent_range=[min(margins),max(margins)],minimum_runtime_factor=factor,maximum_combined_rss_mib=rss,
 evidence=str((f/'evidence.json').relative_to(a)))
status['real_system_mechanisms'][-1:]=[
 'co-conducting train-specific intermittent neural background',
 'crossed latent recording regimes with quiet and burst field limits',
 'joint signed spatial inference with posterior averaging']
strong=controls['strong_competent_baseline']
status['strong_baseline_multi_axis_failed_regimes']=sum(sum(v<0 for v in row.values())>1 for g,row in strong['margins'].items() if g!='Pooled')
def textrow(x):
    return ' | '.join(f'{v:.6g}' for v in x)
report=f"""# Role A verification for Round 2

**ready_for_b** · `{a.name}` · T07_NRE · neuro-signal · CPU linux/arm64

## Research task and upstream integration

Recover the signed evoked map from every trial. A structured second current now passes through the same conductivity-dependent lead field. Its hidden support changes by train. Twenty of 32 trials per train carry this signed interference, with a scalp standard deviation 1.1–1.9 times that of the target. Projecting out a train's largest mode can erase target activity. Retaining it can produce a well-localized map of the wrong source. The reconnection changes gain and cable pattern. Faults, pickup, reference and independent noise also vary across interleaved acquisition regimes. Each regime has 480 quiet and 800 burst trials across the eight sessions. The solver returns exactly one tensor. No labels, training stage, calibration targets or separate subtask are supplied.

`PROVENANCE.md` maps the paper to the pinned checkout and the retained inverse, grid operators and attention. Re-extraction matched the two pairs of real BEM fields, xyz coordinates and lattice indices exactly. The controlled superposition and recording stresses are simulated. Clinical claims are outside scope. The original seven-file public surface, immutable prefixes, five-row smoke check and two-CPU environment remain. Session generation and scoring stay private. The earlier B and C reviews cover Round 1 only. The current verifier adapts the previous independent harness for Role A testing. Role B still needs to verify this round independently.

The private analytic check verified all 160 train partitions and both conditional masks. Reversing every current yielded zero magnitude transport and peak error with relative current and field errors of two. Stress-specific amplitude rescalings gave the expected conditional and pooled errors. Zero and excessive norms were rejected. The public file audit checked timestamps, archive extras and all seven public hashes.

## Discrimination

`r2/replay.py` reconstructs the submitted modules from the six editing commands in the archived solver rollout. It excludes auxiliary shell checks and the scratch test edit. The files are preserved under `a-controls/r1_winner/`. The archived first session produced identical floating point values for all five errors and both norm extrema in the positive replay. Only that session plus its repeat were supplied to the old eight-session harness, so the positive comparison uses the session values. The old harness cannot award a full-suite pass with seven sessions absent.

The old method recovers the measurements, adapts gains and pickup, and assigns one patch per row. That cannot explain an additional intermittent cortical source. Its full Round 2 run passes static, runtime pipeline, physical and resource checks. The PCA control retains the oracle's calibration, robust six-column fits, fault weights, background gating and uncertainty pooling. It re-estimates the background by train-wise robust PCA each iteration. The static control fits a global sensor calibration and spatial mixture. The bypass control moves the complete reconstruction into the spatial stage, handing it unchanged copies in a dictionary. The no-op leaves both files untouched.

| Control | Reward | Checks passed | Worker s | Current | Quiet | Transport mm | Peak | Burst |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
for name,x in controls.items():
    s=x['summary']
    report+=f"| {name} | 0.0 | {34-len(x['failed'])}/34 | {s['worker_wall_sec']} | "+(textrow(s['pooled'].values()) if s['pooled'] else '— | — | — | — | —')+' |\n'
report+="""
Failed ceilings out of five for each complete scientific control follow. The bypass fails the feature contract and the starter fails the static gate.

| Control | Reference | Pickup | Contact | Noise | Pooled |
|---|---:|---:|---:|---:|---:|
"""
for name,x in controls.items():
    if x['margins']:report+='| '+name+' | '+' | '.join(str(sum(v<0 for v in row.values())) for row in x['margins'].values())+' |\n'
report+=f"""
## Inference and acceptance

Conditioning recovers voltage coordinates of the physical inverse, computes masked spatial patch responses under both fields and factors the noise profile. The spatial stage infers the boundary and initializes cable and background loadings. A projected search and robust local fits separate private currents, reference, cable and train-specific activity. Residuals projected off local fits update the train mode and calibration. The train loading shrinks toward a physical patch. Demixed strength informs the burst decision. Spatial attention pools the remaining location and width hypotheses. Each solve uses session inputs only.

The 25 inclusive numerical locks use direct unrounded errors. Each pooled ceiling is strictly below the mean regime ceiling for that metric. Cells show development error / validation error / ceiling followed by both margins in percent. Margin is 100 × (1 − error / ceiling).

| Scope | Current | Quiet | Transport mm | Peak | Burst |
|---|---:|---:|---:|---:|---:|
"""
for g,row in lim.items():
    cells=[]
    for k,c in row.items():
        def val(run):
            s=run['summary']
            return (s['pooled'] if g=='Pooled' else s['regimes'][g])[k]
        u,v=oracle['dev1'],oracle['validation1']
        cells.append(f"{val(u):.5g} / {val(v):.5g} / {c} ({u['margins'][g][k]:.2f}%, {v['margins'][g][k]:.2f}%)")
    report+='| '+g+' | '+' | '.join(cells)+' |\n'
report+=f"""
## Reproducibility

The development master is {e['dev_seed']}. Validation master {e['validation_seed']} was generated after the freeze. Only the master seed differs. This was the seventh blind draw under the balanced design. The six earlier draws all passed and entered calibration because one or more margins were outside the requested range. One trial reached 29.298% slack under an earlier ceiling. The reported interval describes the final pair of seeds. See `CALIBRATION.md` for all trials and `r2/{f.name}/sensitivity.json` for retrospective checks. Every oracle run passed 34/34, with identical session metrics across cold repeats of each seed and zero maximum absolute component change for the in-process repeat. Headroom spans **{min(margins):.3f}% to {max(margins):.3f}%**. The minimum runtime factor is **{factor:.2f}×**, using the tighter of worker and grader ratios. These measurements apply to the tested seeds on the shared host.

| Run | Reward | Worker s / 510 | Grader s / 560 | Factor | Combined MiB / 3072 |
|---|---:|---:|---:|---:|---:|
"""
for k,x in oracle.items():
    s=x['summary']
    report+=f"| {k} | 1.0 | {s['worker_wall_sec']} | {s['grader_wall_sec']} | {runtime(x):.2f}× | {s['total_rss_mib']} |\n"
report+=f"""
The tagged image `bmebench-a-{a.name}:r2` used linux/arm64. Manual runs used automatic removal, isolated networking, two CPUs, four GiB and two-thread limits for OpenBLAS, OpenMP, MKL and PyTorch.

The private `r2/{f.name}/` directory contains source hashes, a seed-only validation copy, submission hashes, Docker results and `evidence.json`. Run `python3 r2/evidence.py {f.name}` from the authoring directory to recompute the decisions from those receipts. See `r2/README.md` for Docker reproduction and `PUBLIC-HANDOFF.md` for the public file inventory.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
