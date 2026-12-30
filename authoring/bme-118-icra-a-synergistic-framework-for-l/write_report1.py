from verify1 import *
import subprocess
from pathlib import Path
root=folder.parent
id=root.name
tag='bmebench-a-'+id+':r1'
names={'dev7':'Oracle, development','dev7r':'Development repeat','fresh7':'Oracle, validation','fresh7r':'Validation repeat','winner7':'r0_winner','strong7':'strong_competent_baseline','generalization7':'Three-step baseline, validation','decoupled_or_static7':'decoupled_or_static','standalone_bypass7':'standalone_bypass','nop7':'nop','horizon_two7':'horizon_two','cold_guard7':'cold_guard'}
results(names)
records={key:checks(key) for key in names}
data=[summary(records[k][0]) for k in ['dev7','fresh7','winner7','strong7']]
dur=max(records[k][1] for k in list(names)[:4])
seed=(folder/'fresh7.seed').read_text().strip()
intro=f"""# Role A commissioning report, Round 1

**{id}** · T09_BRB · physics-robotics · linux/arm64

## Recovery of the actual winner

The two modules in a-controls/r0_winner come from the recorded session for the supplied successful trial ending in yyRVfTB. I started from the matching Round 0 public modules and applied the 18 recorded patches in order. Its installer copies both files verbatim. The pre-change Docker replay scored 1.0. Its entire results.json equals the Harbor reference (SHA-256 e053f0b67fa645b6f66d49230f06a40c964ffc30747150ebd0b59466ba84faa2). The log, original result and byte comparison are r1/winner-round0.log, r1/r0-reference.json and r1/identity.py. See r1/notes.md and r1/qualification.md for the replay shell, rejected versions and validation design.

The winner fits gain and backlash, filters force with multiple dynamics, forecasts the shaft over 14 steps and optimizes setpoints with segment clearance and a local restoration step. Its original hooks still execute. All 14 target and zone rows now carry only the setpoint at the start of the current interval. Extra rows contain no future information. The estimator's transmission assumption misses cross-section displacements and guide relaxation. The controller receives no advance notice of path curvature and its objective omits distal pointing and cumulative heat. Its Round 1 failure is measured over completed physical runs.

## System and task boundary

The hash-checked parent runs the exported prior and firmware, recomputes the drive from each submitted backbone, and advances the upstream loaded rod by cold boundary solves with 40 integration steps per section. Both mechanical kernels and the deployed coefficients match the pinned checkout byte for byte. See PROVENANCE.md for the mapping. The fixture isolates gain and play from the installed guides. A nine-channel relaxation state then couples axial and transverse commands across cable pairs. The resulting backbone simultaneously determines marker observations at the next sample, the tip, the sight line, and clearance to the two protected structures.

Each protected region stores its own temperature and irreversible exposure from approach onward. Temperature can fall while accumulated exposure persists. Its buffer expands with accumulated exposure. The thermal quantities are normalized phantom indices without clinical calibration. Safety uses all 30 closed segments, stable sphere identities and independent caps. The robot cannot trade one region's dose against the other's. A single violation is fatal to reward even if subsequent samples recover.

Each suite has 12 runs (two orientations each of reversal, lag, occlusion, load step, sweep and payload), 216 approach updates and 999 scored updates. Both the individual runs and the tick-weighted pool must pass all six axes. The public smoke test uses one stationary frame. It contains no private generator data. The unprivileged worker consumes read-only frames one at a time over pipes and returns the estimate, firmware drive and trim. Python call auditing is intended to check integration. It cannot sandbox arbitrary native code.

## Oracle and adversarial controls

The oracle fits the fixture, propagates play and guide displacement and estimates current loads from visible marker residuals. It extrapolates the reference solely from up to four current and past observations. A six-update constrained plan uses two linearizations of a reduced loaded rod. The controller balances pointing, tracking, drive speed and acceleration against two clearance penalties. It uses accumulated squared temperature as a smooth planning surrogate including subthreshold heat. The verifier independently uses the exact thresholded exposure rule and full-resolution geometry.

The independent three-step baseline fits the calibration with bounded nonlinear least squares. It models the cross-plane guide and play, filters marker-derived loading, extrapolates current motion quadratically, carries temperature and exposure, and performs two bounded least-squares updates using 31-node nonlinear rollouts. The static alternative uses a loaded nominal shaft and damped local tip inverse. The bypass solves an independent inverse problem outside the two hooks. It and nop fail the explicit source prerequisite. horizon_two retains the oracle with a two-step horizon. cold_guard retains its six-step coupled model and aiming task with fixed clearance penalties in place of thermal history.

## Docker evidence

The image `{(folder/"image7.txt").read_text().strip()}` was built from the authorized arm64 base with network disabled and tagged `{tag}`. Each container used automatic removal, no network, two CPUs and a 3 GiB memory and swap limit. Each verification had a 560 s guard inside the 600 s task timeout. The slowest oracle ran in {dur:.3f} s, giving {560/dur:.2f}× internal and {600/dur:.2f}× external headroom. All reported times cover the verifier. Results were identical between repeats at each seed. The development suite uses root 3409701 and the validation suite uses {seed}, drawn after r1/freeze7.sha256. Only the seed assignment in the container copy of the private generator changed. Runs 1, 2, 4 and 6 are fixed regression cases drawn from earlier development sweeps. They exercise the largest observed lag-related exposure, occlusion error, sweep tracking error and reversal demand. Each of the other eight runs draws a new transmission, fixture, measurement noise, load phase and orientation. All six families are represented among those eight held-out runs. The oracle and the negative controls never see the seeds or the run number. No results are used as inputs.

| Implementation | Passed cases | Failed families of six | Reward | Seconds | Peak MiB | Log in r1 |
|---|---:|---:|---:|---:|---:|---|
"""
for k,label in names.items():
    cs,t,r=records[k]
    families=len({c['family'] for c in cs[:-1] if not c['pass']}) if len(cs)>1 else '—'
    mem=int(re.search(r'peak (\d+)',(folder/(k+'.log')).read_text())[1])/(1<<20)
    intro+=f"| {label} | {sum(c['pass'] for c in cs)}/{len(cs)} | {families} | {r:.1f} | {t:.3f} | {mem:.2f} | {k}.log |\n"
intro+="""
### Failures across individual runs

Pooled failures are excluded from the counts below.

"""
for key in ['winner7','strong7','generalization7','decoupled_or_static7','horizon_two7','cold_guard7']:
    rows=records[key][0][:-1]
    bad=Counter(k for row in rows for k in row['failures'])
    intro+=f"- **{names[key]}** failed {sum(not c['pass'] for c in rows)}/12 runs. "+', '.join(f"{k} ({v})" for k,v in sorted(bad.items()))+".\n"
intro+="""
## Continuous margins

The denominator is the limit. The clearance floor uses observed minus limit. All ceilings use limit minus observed. Each worst value is the extremum across the suite, independently for each metric. Actuator fractions use componentwise maxima over all updates. Rounding is for display only.

| Metric | Limit | Dev | Margin | Validation | Margin | R0 winner | Strong |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for i,(axis,lim) in enumerate(zip(metrics,limits)):
    row=[x[i] for x in data]
    intro+=f"| {axis} | {lim:g} | {row[0]:.6f} | {margins(data[0])[i]:.2%} | {row[1]:.6f} | {margins(data[1])[i]:.2%} | {row[2]:.6f} | {row[3]:.6f} |\n"
intro+="""
## Audit and reproduction

From this directory run `python3 r1/identity.py`, `python3 audit.py` and `bash rerun1.sh`. The last script rebuilds, repeats the two suites and all controls, checks the results and removes the tag. The archived winner can also be tested on the unmodified archived benchmark with `bash reproduce0.sh` as a separate operation. The final acceptance evidence is the set of logs in the table. Earlier logs reflect development workloads. The final control hashes are in r1/controls7.sha256. The primary private checker is verify1.py. It independently reconstructs RMS pooling from run lengths, rechecks all verdicts, and checks repeated cases and the runtime budget. The private rig checks include endpoint and segment interiors, heat retention, starting geometry, packet timing, policy dependence and trial bounds. The independent guide calculation in validate1.sh matched 288 updates to 1e−9 mm and checked the new cases across all six families. See r1/rig7.log and r1/validation7.log. The release surface is recorded in PUBLIC-HANDOFF.md.
"""
(root/'A-REPORT.md').write_text(intro)
status=json.loads((root/'A-STATUS.json').read_text())
rows=records['strong7'][0][:-1]
m=margins(data[0])+margins(data[1])
status.update(status='ready_for_b',round=1,real_system_mechanisms=['Upstream loaded three-section boundary solve and deployed prior and servo','Cable play, delayed sheath displacement and cross-plane routing','Causal intermittent marker feedback and distal-axis steering','Two moving temperature states with irreversible exposure and growing clearance buffers'],wrong_controls_failed=7,control_rewards={names[k]:records[k][2] for k in list(names)[4:] if k!='generalization7'},strong_baseline_failed_regimes=len({c['family'] for c in rows if not c['pass']}),strong_baseline_failed_runs=sum(not c['pass'] for c in rows),strong_baseline_multi_axis_regimes=len({c['family'] for c in rows if len(c['failures'])>=2}),r0_winner_reward=0.,oracle_dev_reward=1.,oracle_validation_reward=1.,oracle_deterministic=True,oracle_max_seconds=dur,guard_headroom=560/dur,margin_min=min(m),margin_max=max(m),validation_seed=int(seed),development_seed=3409701,held_out_runs=8,fixed_regression_runs=[1,2,4,6],hidden_families=6,oracle_runs=4,evidence='A-REPORT.md')
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
