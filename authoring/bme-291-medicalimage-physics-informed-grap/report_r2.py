from verify_r2 import *
import subprocess
subprocess.run(['python3','-B','verify_r2.py'],check=True)
subprocess.run(['python3','-B','audit.py'],check=True)
old=json.loads((A/'round1/A-STATUS.json').read_text())
def margins(name):
 return [v['headroom_pct'] for row in read(name)['metrics'].values() for v in row.values()]
def seconds(n): return int((runs/n/'ns').read_text())/1e9
times=[seconds(n) for n in oracle]
validation={(g,m):v["headroom_pct"] for g,r in read("fresh1")["metrics"].items() for m,v in r.items()}
heads=margins('dev1')+list(validation.values())
status=dict(old,status="ready_for_b",wrong_controls_failed=sum(read(n)["reward"]==0. for n in controls),real_system_mechanisms=[
 'Dual-VENC complex partial volume with slab motion, beat drift and coherent folding across graph nodes',
 'Localized jet displacement with transverse redistribution, no slip and section flux conservation',
 'Graph continuity, convective and viscous momentum, projected wall traction, jet core velocity and gaps'],
 round=2,controls={n:read(n)['reward'] for n in controls},
 oracle_rewards={n:read(n)['reward'] for n in oracle},
 strong_baseline_failed_regimes=sum(read(controls[1])['families'][f'R{i:02}']['fail']>0 for i in range(1,7)),
 cases_per_regime=80,dev_seed=read('dev1')['seed'],fresh_seed=read('fresh1')['seed'],
 headroom_pct=[min(heads),max(heads)],headroom_scope="each of 42 limits in both independent release populations",
 per_seed_headroom_pct={read(n)['seed']:[min(margins(n)),max(margins(n))] for n in ['dev1','fresh1']},
 worst_runtime_margin=580/max(times),
 archived_replay_reward=read('replay')['reward'],results_dir='runs-r2',
 oracle_seconds=dict(zip(oracle,times)))
text=f"""# Role A | Round 2

**{A.name}** · T06_CPS · physics-robotics · ARM64 CPU

## Decision

Ready for independent Role B review. The archived solution scores 1.0 against Round 1 and 0.0 against Round 2. The contract, hidden generator, solution and control implementations live in separate trees. PUBLIC-HANDOFF.md contains only public details and hashes.

## System changes

The task still returns a single peak-systolic velocity field. The same immutable upstream graph operations compute the velocity Jacobian, Laplacian, continuity, pressure-free momentum and tangential wall traction. The CPU implementation uses the given outgoing edges. The upstream revision is {old['commit_sha']}. See PROVENANCE.md and UPSTREAM-LICENSE for scope and distribution obligations.

The earlier winner fit a global spectral field to wrapped two-compartment signals with a beat factor and fraction offset. Now every slab and acquisition also has two unknown tilt angles and an unknown coherent donor contribution. The specified donor may itself be masked. Its scanner background and velocity enter before corruption. Motion changes the projection of high axial speeds onto transverse axes. A real, spatially local jet shift drives lateral redistribution, and a circulation change can lag the shift. This separates persistent anatomy from abrupt acquisition changes. Coverage also falls near the jet. No latent variables or regime identifiers reach the candidate.

Jet measures axial velocity at the six fastest reference locations per section. A displaced high-speed core incurs error even if its maximum speed is right. Excess smoothing suppresses peaks and wall gradients. A flexible local fit can instead follow corrupted vectors, damaging continuity and momentum and extrapolating poorly across holes. A tilting slab can mimic secondary flow. The grader separately enforces speed, wall no-slip and flux at all 25 sections, including end planes, on every scored case. Pooled limits are tighter than the average corresponding regime limits.

The private solution uses a robust quadratic stationary fit, a flux-normalized disk model, divergence-compatible lifts for changing axial modes, smooth and localized axial functions and independent circulation. A higher-VENC initialization constrains the wrap search. The coupled complex fit differentiates through both signal locations and estimates slab nuisance parameters together with a shared field. It has no seed, regime, truth or fitted case lookup. The manufactured flow and motion models are research approximations without clinical validation.

## Mechanical evidence

Replaying the recorded workspace edits on the archived starter reproduced every metric record of the winning Harbor trial. See a-controls/r1_winner/README.md and verify_replay.sh. The immutable prefixes match across versions. The same source files were installed without adapters on Round 2. Control runs are under runs-r2 in directories named for the control. Each release run retains its input digests, reward and individual checks, plus unrounded metrics for completed numerical runs. Standalone and nop failures reflect integration checks. Accuracy evidence comes from the numerical controls.

| Run | Reward | Checks passed | Seconds | Failed regime groups | Failed continuous limits |
|---|---:|---:|---:|---:|---:|
"""
for n in ['replay']+controls+oracle:
 r=read(n)
 count=r['counts']
 failed=sum(r['families'].get('R%02d'%i,{}).get('fail',0)>0 for i in range(1,7))
 scored='Pooled' in r.get('metrics',{}) and 'Blind' in r['metrics']['Pooled']
 f=sum(v['passed']==False for row in r['metrics'].values() for v in row.values()) if scored else '—'
 text+=f"| {n} | {r['reward']} | {count['pass']}/{count['total']} | {seconds(n):.2f} | {failed if scored else '—'} | {f} |\n"
text+="""
The strong control jointly fits both encodings, rotation, folding, beat and bias with the full wrap search. It models axial variation by a global polynomial expansion through degree five with additional high-order variance, omitting localized basis functions. The static control retains local flow, folding and bias estimation but assumes velocity frames are already registered. The standalone control installs a complete reconstruction in main.py, bypassing the required FEM import. It passes smoke and is rejected for changing the prefix. Nop leaves the starter unimplemented.

| Pooled errors | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
"""
for n in controls[:3]+['dev1','fresh1']:
 text+=f"| {n} | "+' | '.join(f"{v['value']:.7f}" for v in read(n)['metrics']['Pooled'].values())+' |\n'
text+=f"""
## Headroom and repeatability

Each scored population has 80 independent vessels per regime, 480 total. The larger inverse fit motivated reducing the count from 864 to preserve the CPU margin. There are three extra stage comparisons and four scrambled repeats. Scores and limits are compared without rounding. Each cell below gives development / independent validation headroom in percent, computed as 100 × (1 − error / ceiling).

| Group | Jet | Secondary | Wall | Continuity | Momentum | Blind |
|---|---:|---:|---:|---:|---:|---:|
"""
for g,row in read('dev1')['metrics'].items():
 text+=f"| {g} | "+' | '.join(f"{v['headroom_pct']:.2f} / {validation[g,m]:.2f}" for m,v in row.items())+' |\n'
text+=f"""
Development seed {status['dev_seed']} and fresh seed {status['fresh_seed']} each produced identical metric records in two clean runs. The alternate seed changes vessel generation, schedule and direct-stage examples. For development and the independent validation set, minimum and maximum headroom were {min(heads):.3f}% and {max(heads):.3f}%. Slowest full test.sh run took {max(times):.3f} s, giving {580/max(times):.2f}× against the stricter 580 s budget. Peak worker RSS was {max(read(n)['peak_rss_mib'] for n in oracle):.2f} MiB. These are manual Docker runs. No Round 2 native Harbor or new solver gate is claimed.

{(A/'calibration-note.md').read_text().strip()}

## Independent checks and reproduction

The generator audit checks fold validity, geometry, masks, input ranges, reference wall, flux and speed. confirm_metrics.py checks all six metrics independently on reference and perturbed fields. The upstream comparison executes the original PyTorch operators with a CPU scatter mean and the same directed edge list.

```text
{(runs/'data.log').read_text().strip()}
{(runs/'parity.log').read_text().strip()}
{(runs/'formulas.log').read_text().strip()}
```

Build with ./build.sh and run ./run.sh oracle trial-dev or ./run.sh oracle trial-fresh {status['fresh_seed']}. Use ./run.sh <control> <new-run-name> for the controls. Rebuild with the archived environment to repeat the historical replay. The wrappers use the specified CPU and thread limits, offline networking, automatic removal and exit cleanup. The worker runs as nobody with one BLAS thread. Only the root grader sees the reference field. The public smoke uses an identity fold and checks shapes and finiteness only. Run ./release-check.sh to check the saved evidence, archived edits, contract parity, identity screening and the public manifest.
"""
(A/'A-REPORT.md').write_text(text)
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
