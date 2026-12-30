"""Materialize the private engineering report from recorded Docker runs."""
import json
from pathlib import Path
from stats import load, ratios, margins, fingerprint, memory, failures
from subprocess import run
import sys

a=Path(__file__).resolve().parent
run([sys.executable,'check.py','--results'],cwd=a,check=True)
extra=(a/'release_seed').read_text().strip()
audit_seed=(a/'gate_seed').read_text().strip()
seed=(a/'validation_seed').read_text().strip()
dev,blind,final,confirm=[load('gate_'+n+'1') for n in ('dev','fresh','unseen','confirm')]
labels=('voltage_mv','change_mv','delay_ms','pos_mm','vel_mm_s','rel_area')
trials=['dev1','dev2','fresh1','fresh2','unseen1','unseen2','confirm1','confirm2']
runs=[load('gate_'+n) for n in trials]
names=['winner','strong_competent_baseline','joint_cauchy','decoupled_or_static','no_memory','standalone_bypass','nop']
controls={n:load('gate_'+n) for n in names}
arch=load('r0_positive')
winner=controls['winner']
strong=controls['strong_competent_baseline']
values=[v for trial in runs for v in margins(trial)]
time=max(r['elapsed_sec'] for r in runs)
max_local=max(100*(1-min(ratios(r,k).values())) for r in runs for k in labels)

lines=[]
def put(s):
    lines.append(s)
put(f'''# Round 1 engineering report

All eight oracle runs passed. Binding accuracy margins were {min(values):.2f}% to {max(values):.2f}% over four seeds. The largest margin among the 144 individual regime and metric combinations was {max_local:.2f}%. The slowest oracle run took {time:.3f} seconds, giving a factor of {570/time:.2f} against the internal clock. All seven negative controls failed. The recovered prior winner passed the archived verifier and missed all six accuracy limits in every new regime.

## Decision and scope

The two-process online reconstruction task is ready for independent Role B review. The previous B and C reports concern Round 0. Round 1 reuses the calibrated instrument and adapts the earlier verifier for the streaming contract. This is a Role A Docker evaluation. No new Harbor solver result is claimed.

The rig has 32 independent rows, each with 16 consecutive 1200 ms beats per regime. The six runs contain 3,072 scored beats, 22,118,400 voltage samples before masking, 196,608 signed displacement measurements and 29,491,200 frame-vertex positions. A generator yields one tick and resumes only after acquisition, reconstruction and scoring have committed. The two child processes see read-only arrays. Two small outage runs with different row counts repeat in reverse order. The reference runs separately, with its own encoder and geometry code. It checks the fixed source prefix and phantom digest. Every beat has hard bounds on state, displacement and cyclic frame motion and must preserve orientation on all 168 scored triangles. Neither the process boundary nor the file policy purports to sandbox malicious code running as root.

The unobserved fixture displacement moves the phase-encoded probe. The electrode carrier relaxes toward that displacement over successive beats. Its loading lies in the same spatial subspace as the heart signal. True tissue motion depends on the clean ECG and reserve, and the measured projection folds after probe drift, track offsets and outliers. Treating an entire batch as one trajectory would mix independent hearts. The beat-to-beat voltage increment compares irrevocable estimates. The delay metric compares all 66 pairs of the three reference-relative bands. Both the true and predicted surfaces use the clean II clock even under a prolonged II outage.

## Grounding and implementation

The source pin, license and scientific scope are in PROVENANCE.md. The executable trees of both extracted methods match the pinned encoder via prove.py. A Docker equivalence check compared voltage, delay, projected tracks and positions with the independent renderer at absolute and relative tolerance 1e-12. Exact-state score was zero error. Removing phase features at the same latent state changed the position by 0.68025 mm vector RMS and the ideal tracks by 0.51939 mm RMS. See results/r1/gate_mechanism/log. The new acquisition physics are synthetic engineering stress tests. No patient data or pretrained generator is required.

The oracle retains the colored-noise pulse and baseline fit. It propagates the joint mean and covariance of 25 heart coefficients, three fixture displacements and three electrode loads per rig. The voltage likelihood acts on loaded coefficients. Competing contact hypotheses use leave-one-contact-out covariance across all four observables. The projected displacement likelihood uses periodic residuals and eliminates the shared track intercept. Local motion derivatives use band translations, with repeated evaluations of the actual calibrated delays. The persistent estimate resets at tick zero. Only public inputs enter the estimator.

## Reconstruction of the previous winner

The private r0_winner directory contains both complete submitted modules, run.sh, the original Harbor result, replay.py and a hash log. The replay uses the ten file-edit commands from the successful session against the archived starter. No changes to either module were made for the new protocol. The phantom and encoder starter are unchanged. The zero legacy rho vector correctly expresses independence between neighboring rows.''')
put(f'''
The same modules passed {arch["counts"]["pass"]}/39 archived checks in {arch["elapsed_sec"]:.2f} s. All 72 historical regime values and all six pooled scores match the original trial exactly. In Round 1 the same code completed all six regimes and failed {len(failures(winner))} accuracy checks. All boundary, determinism, resource and physical checks passed for that submission. The old approximation can absorb electrode loading as physiology, treats folded values as ordinary displacements and cannot use earlier ticks.

## Docker discrimination

Each row uses its own clean container and the final checks. Columns after the time are pooled errors in contract order. A dash means the submission provided no result for that interface. The `results/r1/gate_*` directories include exact case details, results.json and reward.txt under verifier/. The winner directory there is gate_winner.

| Trial | Reward | Regimes failing accuracy | Seconds | Voltage | Change | Delay | Position | Velocity | Area |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|''')
for name,r in [('oracle',dev)]+list(controls.items()):
    nums=' | '.join(f'{r["pooled_metrics"][k]:.6g}' if k in r['pooled_metrics'] else '–' for k in labels)
    count=len(failures(r)) if r['pooled_metrics'] else '–'
    put(f'| {name if name!="winner" else "r0_winner"} | {r["reward"]} | {count} | {r["elapsed_sec"]:.2f} | {nums} |')
put('''
The strong baseline has the oracle frontend, full joint covariance prediction, nonlinear tracking fit, fold correction and offset elimination. It uses graduated Huber weights for electrical residuals. The Cauchy variant uses a redescending loss. The static variant retains the exact unconditioned pose and carrier covariance at each tick and fits the current observations jointly. It has no observation history. The rigid-fixture variant keeps the temporal filter and assumes instantaneous electrode response. The standalone variant runs the complete solver behind its own entry point, passes a local interface example and leaves the required modules unimplemented. The no-op uses the untouched image.

| Acquisition load | Strong baseline missed limits | Previous winner missed limits |
|---|---|---|''')
def missed(r,n):
    return ', '.join(next(c['detail']['failed'] for c in r['cases'] if c['name']=='accuracy_limits' and c['family']==n))
for n in dev['regime_metrics']:
    put(f'| {n} | {missed(strong,n)} | {missed(winner,n)} |')
put(f'''
## Calibration and independent confirmation

Development used 419310847327. Pilot work included 321903712. Early trials revealed high variability of a single reference-dependent QRS metric. The electrical change metric and the all-pair multiscale measure replaced the separate QRS and T scores. Two provisional evaluations on 66756570618347 and 225667189880415 both passed. Their most demanding electrical regimes had less than 15% margin. These two draws became calibration evidence. Seed {seed} tested the first split by electrical load. All twelve binding margins passed. The easiest individual delay case had 28.26% margin. Tightening the delay cap from 1.695 to 1.68 ms gave a 14.92% worst delay margin on a further draw, {extra}. The final common delay limit is 1.685 ms. The voltage ceilings distinguish double outages or high burst probability from lower electrical loads. The two pooled voltage ceilings allow for the observed variation across draws. All other limits, oracle code and data law remained fixed during this calibration. The final verification used both preceding draws plus an independent confirmation seed {audit_seed} drawn after the last freeze. Each of the four suites ran twice. No future inputs or seed-dependent code enter the solution.

The table gives 100 × (1 − error/ceiling) for the pooled lock and the most demanding regime for each metric. The latter maximizes error divided by its applicable limit. High-load electrical ceilings apply to contact, reference and compound. All comparisons use unrounded numbers.

| Suite | Metric | Pooled error | Limit | Margin | Binding regime | Error | Limit | Margin |
|---|---|---:|---:|---:|---|---:|---:|---:|''')
for tag,trial in [('Dev',dev),('Fresh',blind),('Unseen',final),('Confirm',confirm)]:
    for k in labels:
        n=max(ratios(trial,k),key=ratios(trial,k).get)
        v=trial['regime_metrics'][n][k]
        cap=next(c['detail']['limits'][k] for c in trial['cases'] if c['family']==n and c['name']=='accuracy_limits')
        x=trial['pooled_metrics'][k]
        lim=trial['pooled_limits'][k]
        put(f'| {tag} | {k} | {x:.8g} | {lim} | {100*(1-x/lim):.2f}% | {n} | {v:.8g} | {cap} | {100*(1-v/cap):.2f}% |')
put('''
## Repeatability and resources

Each SHA-256 covers JSON with sorted keys for the pooled metrics, regime metrics and per-regime physical extrema. All eight final runs passed every check. The time factor uses 570 s divided by verifier elapsed time including shutdown. Memory sums three resident high-water marks, counting shared pages in each process.

| Run | Seconds | Factor | Peak sum MiB | Memory margin | SHA-256 |
|---|---:|---:|---:|---:|---|''')
for n,r in zip(trials,runs):
    put(f'| {n} | {r["elapsed_sec"]:.3f} | {570/r["elapsed_sec"]:.2f}× | {memory(r):.2f} | {100*(1-memory(r)/2160):.2f}% | {fingerprint(r)} |')
put('''
## Reproduction

Build from the task environment with the tag `bmebench-a-bme-182-neurips-from-heartbeat-to-cardioch:r1`. The private verify wrapper accepts an output name, a control directory name or oracle or archive, and an optional seed. It uses a read-only test source copied into the container, with only MASTER_SEED substituted. The archive mode uses the Round 0 tests. The gate_checks script runs the four oracle pairs and six controls. Run `./verify gate_winner r0_winner` and `./verify r0_positive archive` for the paired previous submission. Use unique output names. The wrapper enforces automatic removal, two CPUs, all four thread settings, no networking, a four GiB cgroup and signal cleanup. The verifier sets single-thread BLAS and OpenMP for scoring. The public smoke contains only a single zero-state call. Run `python3 audit.py` and `python3 check.py --results` here to verify public hashes, operator identity, contract limits, repeat hashes, resources and controls. The solver and controls are private. PUBLIC-HANDOFF.md covers the eight public files.''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((a/'r0-record/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',
    real_system_mechanisms=['Causal joint heart, fixture and retained electrode deformation','Reference-relative multi-band ECG conditioning and ventricular mesh motion','Folded displacement tracks and cyclic motion and orientation limits'],
    wrong_controls_failed=len(names),strong_baseline_failed_regimes=len(failures(strong)),
    winner_r0_reward=arch['reward'],winner_r1_reward=winner['reward'],
    verification='Docker linux/arm64',dev_seed=419310847327,tier_validation_seed=int(seed),delay_validation_seed=int(extra),fresh_seed=int(audit_seed),
    oracle_rewards=[r['reward'] for r in runs],minimum_speed_factor=round(570/time,3),
    maximum_individual_margin_pct=round(max_local,3),
    binding_accuracy_headroom_percent=[round(min(values),3),round(max(values),3)])
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
