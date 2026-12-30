from pathlib import Path
import json,re,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def read(name):
 s=(a/'results'/(name+'.log')).read_text().splitlines()
 result={'reward':float(s[-2]),'mem':int(s[-1]),'groups':[]}
 for line in s:
  if line.startswith('family'):result['groups'].append(json.loads(line.split(' ',2)[2]))
  if line.startswith(('pooled','worst')):result[line.split()[0]]=json.loads(line.split(' ',1)[1])
  if line.startswith('max_replay'):result.update(diff=float(line.split()[1]),digest=line.split()[-1])
  if line.startswith('seconds'):result['seconds']=float(line.split()[-1])
 return result
s=(t/'tests/grade.py').read_text()
caps=[ast.literal_eval(re.search(k+r' = np.array\((.*)\)',s)[1]) for k in ('POOLED','WORST')]
keys=['pooled','worst']
axes=['D (ms)','R (ms)','edge (ms)','observed (milliunits)','held (milliunits)']
runs=['dev1','dev2','stress1','stress2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
data={name:read(name) for name in runs+controls}
report=[]
def out(text=''):report.append(text)
out('''# A verification record

## Scope and implementation

T06_CPS. CPU-only ventricular reconstruction in the arm64 physics-robotics image. The task preserves the second inference stage of the paper. Synthetic meshes replace MRI, prescribed activation maps replace an initial QRS fit, and a voltage table substitutes for offline ionic simulations. These synthetic perturbations measure tissue duration and paced waveforms. They have no clinical dose interpretation. The scope excludes whole-heart monodomain translation and clinical validation.

A closed circumferential wall with a tapered lumen, rotating local fibre triads and endocardial activation sources provides 216–252 nodes and 720–840 tetrahedra. Each cohort varies geometry, excitation sites, challenge response, electrode positions and correlated contact interference. Four paced recordings constrain a common baseline and a heterogeneous response to a stronger fifth challenge. The two fields contain regional changes on the same four unknown overlapping patches. A duration error may cancel at a recorded level while reversing the error at full challenge. The edge and electrode criteria penalize both excessive spatial averaging and fitting artifacts as tissue detail.

The immutable pipeline constructs the real trimmed SimulationGeometry smoothing weights, repacks the template through ElectrophysiologyAPDmap.generate_node_apd, and builds PseudoEcgTetFromVM element transforms and electrode vectors. The two method extensions are invoked on those instances. The grader checks SHA-256 of the fixed code and rejects either unchanged starter module. It never imports a participant module into the score process. Only fixed-length float64 output crosses back. Replacing the solver with a standalone package and leaving the pipeline untouched fails. The source checks enforce integration at the API boundary. They are not a security sandbox against arbitrary root code.

The oracle transports lead fields backwards through the row-normalized spatial operator. Its piecewise exact derivatives include both fields, temporal whitening, channel unmixing and offset elimination. Robust iterations transition from Huber weighting to a contaminated-normal model. Joint region elimination uses the local profiled Hessian, followed by candidate support swaps and a sign-conditioned amplitude refit. A separate verifier assembles gradients from homogeneous shape coordinates, applies simultaneous forward averaging directly to voltage suffixes, and independently recomputes all five signals.

Private audit results in results/audit.log cover 12 extra phantoms, finite-difference sensitivities, the duration endpoints, constant voltages and row sums. Maximum direct vs transported replay error there was below 1e-12. The separate fault probes in results/mutations.log scored 0.0 for a left-exclusive smoothing clock, reversed limb lead I, nonfinite duration and negative prolongation. There is one public shape-only smoke fixture. No online or GPU dependency is used.

## Verification

Build from the task root with `docker build -t bmebench-a-bme-174-medicalimage-harnessing-12-lead-ec:dev environment`. Private `benchmark.sh oracle 19284 dev1` and analogous runs mount the solution and controls read-only, use a fresh container with --rm, --network none, --cpus 2 and a 3 GiB memory and swap ceiling, then invoke the actual test.sh. The default grader seed is 19284. Development calibration also used a separate pilot seed 917364821. The independent check used 3807219604 after setting the caps. Every draw uses a fresh generator keyed by seed, family and replicate. Each suite has 600 phantoms and 3,000 beat replays. The log digest covers every ordered per-case five-vector before aggregation.

During a first full run, the uncached verifier needed 104.962 and 121.115 seconds for development, 102.876 and 114.371 seconds for stress. The final verifier caches only geometry-dependent arrays within each case. The travel matrix used for prescribed activation is distinct from its normalized smoothing copy. Every clean signal, including candidate replay, still uses direct voltage propagation. Neither the trials nor any threshold changed. The raw pre-optimization logs are in results/uncached. All per-subject error digests were identical before and after this change for both oracle suites and both quantitative controls.

| Run | Reward | Seconds | Timeout ratio | Peak MiB (cgroup) | Max replay error | Digest |
|---|---:|---:|---:|---:|---:|---|''')
for name in runs:
 v=data[name]
 assert v['reward']==1 and v['seconds']<=120 and v['mem']<=3*2**30
 out(f"| {name} | 1.0 | {v['seconds']} | {600/v['seconds']:.2f}× | {v['mem']/2**20:.2f} | {v['diff']:.3g} | {v['digest']} |")
for name in runs+controls[2:]:
 assert data[name]['digest']==read('uncached/'+name)['digest']
for n in ('dev','stress'):
 assert data[n+'1']['digest']==data[n+'2']['digest']
out('''
## Continuous limits

Headroom is 100 × (limit − measured error) / limit. Each pooled result is the arithmetic mean of the 600 subject RMS values. Each worst result is the largest of the twelve family means. Exact numbers are in the raw logs. Schema, integration, finite outputs, duration ranges and the absolute replay tolerance of 1e-7 are pass/fail invariants. Both runs of each suite passed all of them on all 600 cases.

| Lock | Error | Limit | Dev | Dev margin | Unseen | Unseen margin |
|---|---|---:|---:|---:|---:|---:|''')
for k,limits in zip(keys,caps):
 for j,limit in enumerate(limits):
  d,u=(data[name][k][j] for name in ['dev1','stress1'])
  out(f'| {k} | {axes[j]} | {limit} | {d:.6f} | {100-100*d/limit:.2f}% | {u:.6f} | {100-100*u/limit:.2f}% |')
  assert all(.15<=1-v/limit<=.24 for v in [d,u])
  print(k,axes[j],round(100-100*d/limit,2),round(100-100*u/limit,2))
out('''
## Mechanical controls

The static model uses the supplied nominal and reserve maps with the full forward operator. The standalone control installs a complete working solution in a separate tree. The strong alternative shares the exact forward and sensitivity engine, channel and temporal whitening, nuisance offset projection and robust nonlinear iterations. It runs 18 joint group-penalized IRLS updates, chooses the four strongest paired modes, then uses 10 debiasing updates with the supplied amplitude scales. This is a competitive implementation with access to the same physical model and priors. No output is deliberately perturbed.

| Control | Reward | Pooled D | R | Edge | Observed | Held | Families failing ≥2 local limits |
|---|---:|---:|---:|---:|---:|---:|---:|''')
def fails(row):return sum(x>cap for x,cap in zip(row,caps[1]))
for name in controls:
 v=data[name]
 assert v['reward']==0.
 if 'pooled' not in v:out(f'| {name} | 0.0 | unchanged core | — | — | — | — | preflight |')
 else:
  count=sum(fails(row)>=2 for row in v['groups'])
  out(f'| {name} | 0.0 | '+ ' | '.join(f'{x:.6f}' for x in v['pooled'])+f' | {count}/12 |')
assert count>=4
out()
for name in controls[2:]:
 v=data[name]
 out(f"{name} took {v['seconds']:.3f} s, used {v['mem']/2**20:.2f} MiB at peak and passed consistency with maximum absolute difference {v['diff']:.3g}.")

out('''
### Family detail

Vectors follow the order D, R, edge, observed, held. The last column counts failed family ceilings on the strong control. Conditions are listed in the same order as REGIMES in the private generator. The four entries in the configuration are angular resolution, wall twist in radians, electrode shift in mm and noise correlation.

| Family | Configuration | Dev | Unseen | Strong | Failed axes |
|---|---|---|---|---|---:|''')
regimes=ast.literal_eval(next(n.value for n in ast.parse((t/'tests/wall.py').read_text()).body if isinstance(n,ast.Assign)))
for i,r in enumerate(regimes):
 vals=[data[name]['groups'][i] for name in ['dev1','stress1',controls[-1]]]
 out(f'| {i+1} | {r[0]}, {r[1]}, {r[4]}, {r[7]} | '+' | '.join(', '.join(f'{x:.4f}' for x in row) for row in vals)+f' | {fails(vals[-1])} |')
out('''
These are Docker measurements on the ARM64 host. No claim is made about a blind participant success rate. The task is ready for independent adversarial review.''')
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain='T06_CPS',stack='physics-robotics',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['ventricular APD and regional response inversion','activation-aligned voltage table interpolation','orthotropic spatial smoothing','tetrahedral pseudo-ECG and held-out pacing prediction'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
