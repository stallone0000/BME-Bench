from pathlib import Path
import json,hashlib
P=Path('r3')
seed=json.load(open('seed_spec.json'))
task=Path('../../tasks')/seed['task_id']
assert (P/'dev.json').read_bytes()==(task/'tests/cases.json').read_bytes()
assert (P/'dev.scale').read_bytes()==(task/'tests/scales.json').read_bytes()
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline independent_r1 r0_winner'.split()
runs='dev3 dev4 blind1 blind2'.split()
def read(tag):
 d=P/tag
 start,end,mem=map(float,(d/'time').read_text().split())
 z=json.load(open(d/'results.json'))
 assert z['counts']['total']==22
 return dict(z,reward=float((d/'reward.txt').read_text()),sec=end-start,mib=mem/2**20)
data={k:read(k) for k in runs+controls+['exact_transfer']}
for k in runs+['exact_transfer']:
 assert data[k]['reward']==1 and data[k]['counts']['pass']==22,k
for l,r in zip(runs[::2],runs[1::2]):
 for key in ['families','cases']:assert data[l][key]==data[r][key]
axes='geometry flux uptake pressure radial hoop'.split()
def failures(k):
 return {r['name']:[a for a,x in zip(axes,r['scores']) if x>data[k]['families'][r['family']+'/'+a]['limit']] for r in data[k]['cases'][:16] if not r['passed'] and 'scores' in r}
strong=failures(controls[3])
assert sum(len(v)>=2 for v in strong.values())>=4
lines=['''# Role A repair of arterial perfusion

## Source and scope

The current benchmark contains 16 specimens and six pooled checks. The earlier 12-wall audit predates binding kinetics. The independent Round 1 validation file is byte-identical to the failing suite, including seeds 811391 through 811406. Its SHA-256 is `'''+hashlib.sha256((P/'dev.json').read_bytes()).hexdigest()+'''`. All commands, targets, base errors, physical tolerances and submissions remain subject to independent reconstruction. See PROVENANCE.md for the paper and source mapping.

The supplied state layout, two-point cached profiles, energy derivatives, permeability and global residual assembler run inside the compiled bridge. At each validation hold the verifier reconstructs forces, pressure, saturation and solid area from the submitted solution. It updates mobile and bound inventories, checks every mass balance prefix and changes the next wall properties. Both stress components and internal pressure use paired coarse and refined locations. Returning a vector without solving the wall cannot pass.

## Transfer and calibration

The original limits failed even with exact latent inputs. The revised solver differentiates signed Darcy flow analytically, reuses accepted residuals, profiles clock and load errors, respects the reported kinetic class during assay fitting and restarts ambiguous rate contrasts. It uses a sharper smooth maximum across coupled trajectory errors, updates the tangent with observed nonlinear responses and accounts for clipping in the actual step. All predictions use the production mesh. No latent data or per-wall tables enter the solution.

The repair changes scoring explicitly. The old raw errors are still recorded. A common specimen scale divides five raw errors before aggregation. It is computed from the independent solver at the latent parameters by minimizing the largest weighted mean absolute discrepancy of the first-order responses. A single correction must fit all five fields. Radial stress retains its original normalization because it changes little under material compensation. This local linear model provides a reproducible reference for difficulty, without certifying a global nonlinear optimum. A single worst-case table now applies separately in every family. The raw ratios can exceed one, so a pass does not imply improvement over uncorrected transfer on every field.

The public contract specifies weights, finite differences and all ceilings. Private r3/scale.py builds the sparse linear program, r3/normalize.py reconstructs latent vectors from the frozen seed stream, and r3/scales.sh uses b-controls/solver.cpp at tolerance 1e−10. Only the scale depends on that calculation. Validation uses full nonlinear histories. Seeds 502893 and 926043 started two development stress sets. These exposed a swapped fast/slow assignment and a second washout minimum. A third stress set starting at 3710489 uncovered one mistaken registration mask that led to a failed equilibrium during assay refinement. The revised fit retries alternative masks if clock residuals exceed the readout noise. These three sets are development regressions. After freezing the final code, a new blind set starting at 6582301 changed all 16 walls, sensor draws and schedules. No specimen was filtered or replaced.

## Docker verification

From the authoring directory build the authorized environment with the prescribed dev tag. The command `bash r3/regenerate.sh` reproduced both tests/cases.json and tests/scales.json byte for byte. To generate independent walls use `bash r3/regenerate.sh SEED` with a new positive integer. Install both JSON files together in a disposable copy of tests. Using the old scales with a new suite invalidates grading. Run `bash r3/blind.sh` to regenerate the holdout. Run bash r3/run.sh NAME oracle dev or replace dev with blind. For controls use the control directory name in place of oracle. Each receipt includes the verifier JSON, binary reward, start and end timestamps, and whole-container cgroup memory.peak. Runs use two CPUs, a 3 GiB memory and swap ceiling, no network and zero GPU. Candidate RSS sampling is separate. The verifier allowance is 565 s within 600 s. These are direct Docker runs. Harbor re-verification belongs to Role B.

| Run | Reward | Cases passed / 22 | Histories / 16 | Limits passed / 30 | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|''']
for k,z in data.items():
 lines.append(f"| {k} | {z['reward']} | {z['counts']['pass']} | {sum('scores' in x for x in z['cases'])} | {sum(x['passed'] for x in z['families'].values())} | {z['sec']:.2f} | {z['mib']:.2f} |")
 assert z['mib']<3072
 if k in controls:assert z['reward']==0
lines+=['''
The exact_transfer diagnostic uses privileged knowledge only to isolate transfer. It is excluded from the six wrong controls. The bypass uses approximate wall expansion and filtration. The decoupled fit estimates kinetics but transfers mechanics at independent loads. The strong control performs robust clock and assay identification followed by three coupled corrections minimizing equal-block squared residuals. The two archived controls replay the independent robust transfer and the Round 0 winner. Both archived submissions match the reviewed C++ and Python sources by SHA-256. The strong control misses geometry and flux together on six distinct histories covering all four kinetic families.

| Strong control specimen | Failed axes |
|---|---|''']
for i,v in strong.items(): lines.append(f"| {i} | {', '.join(v)} |")
lines+=['''
## Continuous checks

Margins are 100 × (1 − value / limit) before display rounding. The two runs of each suite agree exactly on all scores, specimen checks and aggregates. Discrete gates require 16/16 valid identifications and completed histories plus 6/6 pooled checks. No fractional allowance applies to binary checks. Exact transfer is shown on the development suite.

| Check | Limit | Dev | Margin | Holdout | Margin | Exact | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|''']
margins=[]
for key in data[runs[0]]['families']:
 row=[key]
 for k in [runs[0],runs[2],'exact_transfer']:
  cell=data[k]['families'][key]
  lim=cell['limit']
  if len(row)==1:row.append(f'{lim:.3f}')
  val=cell['value']
  margin=100*(1-val/lim)
  if k!='exact_transfer': margins.append(margin)
  row.extend([f'{val:.7f}',f'{margin:.3f}%'])
 lines.append('| '+' | '.join(row)+' |')
lines.append("""
## Original counterexamples

These raw errors retain the original D ratios before wall normalization. They show where calibration of the ceilings matters. The raw ratios are recorded alongside every scaled score in the receipts.

| Index | Scale | Geometry | Flux | Uptake | Pressure | Radial | Hoop |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for i in (6,10,12):
 r=data[runs[0]]['cases'][i]
 lines.append('| '+str(i)+' | '+' | '.join(f'{x:.6f}' for x in [r['scale'],*r['raw']])+' |')
lines.append("""
## Stress regressions after repair

| First seed | Cases passed | Reward | Minimum margin | Maximum margin |
|---|---:|---:|---:|---:|""")
for tag,n in [('pilotreg',502893),('freshreg',926043),('holdoutreg',3710489)]:
 z=read(tag)
 assert z['reward']==1
 v=[100*(1-c['value']/c['limit']) for c in z['families'].values()]
 assert min(v)>=15 and max(v)<=24
 lines.append(f"| {n} | {z['counts']['pass']} | {z['reward']} | {min(v):.3f}% | {max(v):.3f}% |")
seconds=max(data[k]['sec'] for k in runs)
peak=max(data[k]['mib'] for k in runs)
lines.append(f'\nThe slowest paired oracle took {seconds:.2f} s, leaving {565/seconds:.2f}× internal and {600/seconds:.2f}× harness coverage. Maximum paired peak was {peak:.2f} MiB.\n')
print(min(margins),max(margins),seconds,peak,strong)
assert min(margins)>=18 and max(margins)<=24 and seconds<=120
Path('A-REPORT.md').write_text('\n'.join(lines))
status={key:seed[key] for key in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],real_system_mechanisms=['moving-boundary finite-element equilibrium','anisotropic solid stress and strain-dependent filtration','two-region binding with occupancy feedback','sensor and assay inversion','coupled coarse to fine transfer'],wrong_controls_failed=len(controls),strong_baseline_failed_histories=len(strong),strong_baseline_failed_regimes=len(set(int(i)//4 for i in strong)),strong_baseline_failures=strong,headroom_percent=[min(margins),max(margins)],slowest_oracle_sec=seconds,peak_mib=peak,holdout_seed=6582301,receipts='r3',report='A-REPORT.md',round=1)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
