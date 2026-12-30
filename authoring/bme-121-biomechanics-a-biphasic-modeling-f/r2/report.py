import json,hashlib
from pathlib import Path
root=Path('r2')
seed=json.loads(Path('seed_spec.json').read_text())
def data(name):
 p=root/name
 d=json.loads((p/'results.json').read_text())
 a,b,peak=map(float,(p/'time').read_text().split())
 d.update(reward=float((p/'reward.txt').read_text()),elapsed=b-a,peak=peak/2**20)
 return d
oracles=['dev1','dev2','holdout1','holdout2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','r0_winner','independent_r1']
runs={k:data(k) for k in oracles+controls}
for k in oracles:
 assert runs[k]['reward']==1 and runs[k]['counts']['pass']==48
for k in oracles+controls:
 assert runs[k]['cases']==json.loads((root/'serial'/k/'results.json').read_text())['cases'],k
for k in controls:assert runs[k]['reward']==0
for k in ('dev','holdout'):assert runs[k+'1']['cases']==runs[k+'2']['cases']
dev,hold,strong=[runs[k]['cases'] for k in ('dev1','holdout1','strong_competent_baseline')]
audit=json.loads((root/'audit.json').read_text())
assert len(audit)==16
def margin(r):return 100*(1-r['value']/r['limit'])
margins=[margin(r) for rows in (dev,hold) for r in rows[17:-1]]
mx=max(runs[k]['elapsed'] for k in oracles)
peak=max(r['peak'] for r in runs.values())
assert min(margins)>=15 and max(margins)<=28 and mx<=120 and peak<=3072
lines=[]
add=lines.append
add("""# Role A repair of the arterial perfusion task

## Outcome and scope

All four oracle trials passed. Each repeat reproduced all 48 case records exactly, including the 96 specimen scores. Timings and memory are separate measurements. Six controls failed. The test keeps the original eight independent fixtures in order, including the counterexample at index 4. The original verifier snapshot in r2/b-original matches b-controls/freeze.sha256. The updated test has a new freeze in r2/freeze.sha256. Role B should use the new public handoff and verifier for review.

The earlier common transfer weights put too much emphasis on transport relative to pressure and hoop stress. With exact material inputs, even a local smooth minimax fit against the old ceilings reached roughly 128% of the worst allowed value on specimen 4. This is a local diagnostic only. No global lower bound is claimed. The repair changes both the fit and the ceilings. It does not claim a pass against the old limits.

## Physical execution

The source mapping and scope of the synthetic extensions are in PROVENANCE.md. The original double precision global assembler and two-point element kernels determine the moving radii, nodal displacement and signed flux. The oracle differences local element forces and resistance, borders the tangent with global variables, and damps the Newton step. The bridge reassembles after every solve. The private reference uses centered differences on the full system to generate independent n and 2n responses. During grading, separate Python quadrature checks pressure, both effective stresses, endpoint motion, orientation, saturation, force and solid area. The verifier propagates two moving pore regions using the returned states, checks each tracer mass prefix and feeds binding back into subsequent stiffness, pre-stretch and permeability.

Inversion compares both coupling laws, projects out individual gauge loads, selects registration omissions and estimates the shared drifting clock. The assay fit handles both arrival times, filtering, offsets and two corrupt detector pairs. Profiled joint refinement couples the two runs. The revised transfer uses smaller logarithmic differences, rebalances the six physical errors, updates the tangent by the observed secant, and retains the best actual nonlinear trajectory over five corrections. Filter and offset trials reuse identical physical trajectories. A direct solve with continuation fallback accelerates internal simulation. The mandatory three-load bridge certification stays unchanged. No specimen lookup, labels, verifier data or reference code enter identification.

## Workload and calibration

There are sixteen physical histories across four kinetic families. Indices 0–7 are the B specimens. Indices 8–11 use different walls and bolus order. Indices 12–15 retain adversarial schedules from a second development draw on matched walls. The seed pairs are specified by tests/specimens.py. The first two 12-case calibration runs under the old ceilings are in r2/calibration and r2/validation. Neither counts as a final pass. The revised ceilings use the observed pooled means and family maxima divided by 0.795 and rounded up to 0.005. Both pooled means and per-family maxima remain binding. Neither the definition of the scores nor any physical tolerance changed.""")
add(f"""
After freezing, independent seed {(root/'holdout.seed').read_text().strip()} produced a paired stress suite. It redraws the clock, detector memory, untreated acquisition and errors, assay pressures and dwell times, and detector errors. It perturbs wall dimensions by up to 0.1%, continuous material and kinetic parameters by 0.2%, validation pressures after the reference hold by 0.5% and durations by 1%, clipped to the contract. This tests repeat experiments around the same validation schedules and kinetic families. It does not establish margins on arbitrary new wall designs or new command distributions.

## Docker receipts

The serial verifier passed all four oracle trials but took 127.16 seconds on the slowest holdout. The final verifier evaluates independent specimens on two workers with a shared deadline, aggregate unprivileged RSS monitoring and deterministic result order. Only tests/run.py and the public concurrency note changed after the first freeze. Every final case record matches its serial counterpart in r2/serial. Both versions use the same prespecified holdout seed and all thirty quantitative limits remain unchanged.

All trials use the authorized ARM64 CPU base, root build environment, offline network, two CPUs, no GPU, 3 GiB memory and no additional swap. The manifest provides 4096 MiB. The verifier samples aggregate unprivileged RSS. The table uses the container cgroup peak, including trusted work. The slowest oracle took {mx:.2f} s, giving {565/mx:.2f}× inside 565 s and {600/mx:.2f}× against Harbor. These are direct Docker replays. The earlier native Harbor results predate the repair.

| Run | Reward | Checks passed / 48 | Valid histories / 16 | Accuracy passed / 30 | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|""")
for k,r in runs.items():
 rows=r['cases']
 add(f"| {k} | {r['reward']} | {r['counts']['pass']} | {sum(x['pass'] for x in rows[1:17])} | {sum(x['pass'] for x in rows[17:-1])} | {r['elapsed']:.2f} | {r['peak']:.2f} |")
add("""
The starter is untouched. The bypass estimates thin-wall compliance and Darcy flow. The decoupled fit estimates the assay kinetics, then corrects mechanics at independent loads. The strong control fits both coupling modes, clock and assay, propagates all holds and iterates a six-block normalized least-squares mesh correction. The recovered round-zero winner remains unchanged. independent_r1 replays Role B’s separate strong implementation with the same original source files. The control sources are under a-controls. The starter smoke reports a failed load as expected. The installed solution returns shape (2, 9).

| Strong control | Failed limits | Axes |
|---|---:|---|""")
for i in range(17,47,6):
 failed=[r['family'] for r in strong[i:i+6] if not r['pass']]
 assert all('scores' in r for r in strong[1:17])
 add(f"| {strong[i]['name']} | {len(failed)} | {', '.join(failed) or 'None'} |")
misses={}
for r in strong[1:17]:
 b=[x for x in strong[17:-1] if x['name']==r['family']]
 fail=[x['family'] for v,x in zip(r['scores'],b) if v>x['limit']]
 if fail:misses[r['name']]=fail
assert len(misses)>=4 and len(set(sum(misses.values(),[])))>=2
add("\nThe coupled least-squares control fails on five distinct physical histories across three of the four kinetic families. Failed specimen indices and axes are "+", ".join(k+" ("+", ".join(v)+")" for k,v in misses.items())+". Its pooled scores pass. The family maxima prevent compensation across histories.")
add(f"""
## Accuracy

Headroom is 100 × (1 − score / ceiling). Across all 60 binding comparisons it ranges from {min(margins):.3f}% to {max(margins):.3f}%. The hard checks are binary. All four oracle runs passed build, all sixteen complete histories and the resource check. Each history requires 48 bridge solves and 16 full physical and inventory audits. The two discrete choices are latent variables with no separate accuracy threshold. The returned coupling must be 0 or 1.

| Statistic | Axis | Ceiling | Dev | Margin % | Holdout | Margin % | Strong |
|---|---|---:|---:|---:|---:|---:|---:|""")
for d,h,s in zip(dev[17:-1],hold[17:-1],strong[17:-1]):
 add(f"| {d['name']} | {d['family']} | {d['limit']:.3f} | {d['value']:.7f} | {margin(d):.3f} | {h['value']:.7f} | {margin(h):.3f} | {s['value']:.7f} |")
add("""
## Rapid fixation regression

The diagnostic uses exact inputs before transfer and reconstructs the results with the independent history evaluator. It is excluded from rewards. The columns below compare the original Role B cases with their updated public family ceilings.

| Index | Axis | Identified | Exact input | Ceiling | Identified margin % | Exact margin % |
|---|---|---:|---:|---:|---:|---:|""")
for i in [4,5]:
 for r,x,y in zip(dev[35:41],dev[1+i]['scores'],audit[i]['scores']):
  b=r['limit']
  add(f"| {i} | {r['family']} | {x:.7f} | {y:.7f} | {b:.3f} | {100*(1-x/b):.3f} | {100*(1-y/b):.3f} |")
add(f"""
Across all sixteen exact-input replays the largest discrepancy between the oracle fine solve and the independent fine reference, relative to the uncorrected mesh error, was {max(r['max_reference_delta'] for r in audit):.3g}. The minimum denominator was {min(r['min_denominator'] for r in audit):.3g}. No floor was active.

## Reproduction

From this authoring directory, use the following commands. Each trial stores results.json, reward.txt and time under r2. The time file contains start and end seconds and cgroup peak bytes. The reference build is an offline fixture generation step. The handoff hashes cover all public files. The new verifier digest supersedes the historical B snapshot for this repair.

```bash
id=${{PWD##*/}}
t=$(realpath ../../tasks/$id)
tag=bmebench-a-$id:dev
docker build --network none -t "$tag" "$t/environment"
(cd "$t" && sha256sum -c "$OLDPWD/r2/freeze.sha256")
cmp r2/dev.json "$t/tests/fixtures.json"
bash r2/holdout.sh
for k in 1 2; do
  bash r2/run.sh dev$k oracle dev
  bash r2/run.sh holdout$k oracle holdout
done
for name in {' '.join(controls)}; do
  bash r2/run.sh "$name" "$name" dev
done
bash r2/audit.sh
docker rmi -f "$tag"
```
""")
Path('A-REPORT.md').write_text('\n'.join(lines))
status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
 real_system_mechanisms=['moving-boundary finite-element equilibrium','anisotropic prestretched arterial wall','strain-dependent filtration','clock and assay identification','two-region uptake with occupancy feedback','coarse-to-fine coupled mesh correction'],
 wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(misses),strong_baseline_failed_kinetic_families=3,strong_baseline_failures=misses,
 control_rewards={k:runs[k]['reward'] for k in controls},oracle_rewards=[runs[k]['reward'] for k in oracles],
 specimens=16,continuous_checks_per_suite=30,headroom_percent=[min(margins),max(margins)],
 holdout_seed=int((root/'holdout.seed').read_text()),slowest_oracle_sec=mx,runtime_headroom_factor=565/mx,
 peak_mib=peak,report='A-REPORT.md',receipts='r2',round=1)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
