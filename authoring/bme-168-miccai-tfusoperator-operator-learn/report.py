import os, json, ast, re, hashlib
from pathlib import Path
task=Path(os.environ['T'])
seed=json.loads(Path('seed_spec.json').read_text())
def values(filename,name):
    for n in ast.parse((task/'tests'/filename).read_text()).body:
        if isinstance(n,ast.Assign) and n.targets[0].id==name:
            return ast.literal_eval(n.value.args[0] if isinstance(n.value,ast.Call) else n.value)
families=values('cases.py','families')
pooled=values('grade.py','LIMIT')
worst=values('grade.py','WORST')
def log(name):
    return Path(name+'.final.log').read_text()
def scores(name):
    return [list(map(float,row.split()[1:])) for row in log(name).splitlines() if row.split() and row.split()[0] in [str(i) for i in range(1,13)]+['pooled','worst']]
def stats(name):
    s=log(name)
    m,sec=re.search(r'real\s+(\d+)m([0-9.]+)s',s).groups()
    return int(m)*60+float(sec),int(s.splitlines()[-1])/2**20, re.search(r'^[01]\.0$',s,re.M)[0]
def fmt(x):
    return ' | '.join(f'{v:.9f}' for v in x)
dev,unseen='dev1','fresh3'
strong='strong_competent_baseline'
controls=['nop','standalone_bypass','decoupled_or_static',strong]
runs=[dev,'dev2',unseen,'fresh4']
s=scores(strong)
def locks(row,fam):
    return [x*2.5/fam[2]>y for x,y in zip(row,worst)]
def failed(s):
    return [sum(locks(r,f)) for r,f in zip(s,families)]
n=sum(v>=2 for v in failed(s))
for oracle in runs:
    assert len(scores(oracle))==14 and stats(oracle)[2]=='1.0'
assert scores(dev)==scores('dev2') and scores(unseen)==scores('fresh4')
assert all(stats(c)[2]=='0.0' for c in controls)
assert len(s)==14 and n>=4
assert all(x>y for x,y in zip(s[12],pooled))
limits=pooled+worst
labels=['Delay RMS (µs)','Log transmission RMS','Field','Half-maximum','Peak']
keys=['D','A','F','H','P']
metrics=''
for i,l in enumerate(limits):
    d,u=[scores(k)[12+i//5][i%5] for k in (dev,unseen)]
    margins=[100*(1-x/l) for x in (d,u)]
    print(i,d,u,margins)
    assert all(15<=x<=24 for x in margins)
    metrics+=f"| {['Pooled','Worst scaled'][i//5]} | {labels[i%5]} | {l:.5f} | {d:.9f} | {margins[0]:.2f}% | {u:.9f} | {margins[1]:.2f}% |\n"
results=''
for name,detail in zip(controls,['Untouched encoder raises NotImplementedError','Independent CLI predicts a smoke volume but leaves required hooks absent','Bulk transmission with no phase correction trips the per-volume peak guard',f'All five pooled axes exceed limits, {n} regimes fail at least two local limits']):
    results+=f'| {name} | {stats(name)[2]} | {detail} |\n'
rows=''
for r,f in zip(s,families):
    fail=', '.join(k for k,violation in zip(keys,locks(r,f)) if violation) or 'none'
    rows+=f"| {f[0]} | {f[2]} | {fmt(r)} | {fail} |\n"
timing=''
for name in runs+controls:
    sec,rss,reward=stats(name)
    timing+=f'| {name} | {sec:.3f} | {rss:.2f} | {reward} |\n'
maximum=max(stats(k)[0] for k in runs)
assert maximum<=120 and max(stats(k)[1] for k in runs+controls)<=3072
text=f"""# Role A verification

## Scope

The official model is configurable and runs on ARM64 CPU. This task uses a fixed compact instance, avoiding a GPU reservation and external checkpoint or clinical data access. The private citation, provenance, model dimensions, scope changes and original symbol map are in PROVENANCE.md. The synthetic probe model is a local coherent approximation. It makes no claims about clinical dosing, patient accuracy or the time cost of the original full-wave solver.

Private training used seeds 729 and 3984 and 2,501 optimizer steps on analytic beams. The final holdout relative L2 was 0.04370 on 48 synthetic sector examples. The 375,920-byte little-endian float32 vector has SHA-256 {hashlib.sha256((task/'environment/bank.f32').read_bytes()).hexdigest()}. All verification runs load identical weights and perform inference only. The package includes the MIT license.

## Coupled implementation

The three extension points prepare paired physical grids, construct sector kernels, recover a shared delay and log correction for each sector and predict coherent pressures on unseen drives. The five official source modules implement coordinate-aware dual encoding, condition-dependent latent propagation and query decoding. All 48 raw volumes per phantom pass through this network. The training target is an attenuated and shifted 3D beam through a tilted partial-volume slab. The calibrated array pressure is the modulus of the summed sector phasors. The inverse problem uses only coded, magnitude-only hydrophone data. Trigger slips, affine drift, impulsive errors and changes in skull properties prevent single global gain correction.

The trusted process verifies hashes of the original code prefixes, weights and harness, imports only frozen model code from a temporary directory, and synthesizes targets independently. The worker runs the required method sequence as uid 65534 and sends fixed-size numerical buffers. The parent compares all seven tensor inputs, the entire complex field bank and a separate synthesis using the returned certificate. Hidden truth, quality metrics and the reward file stay out of the worker protocol. In ablate.py, zeroing one input tensor at a time on a separate phantom changed the output by these relative L2 amounts.

```
{Path('ablation.log').read_text().strip()}
```

The reference separates spectral initialization and robust complex phase retrieval from multi-band delay unwrapping. A consensus over pairwise delay differences resolves independent phase gauges. Joint Gauss–Newton updates use analytic amplitude derivatives and a centered delay gauge. The burst step jointly selects trigger rotation and adjacent corrupted pair, profiles out affine drift on the remaining observations and updates all sectors with the pilot residuals. No hidden seeds or fitted answers are in the solver.

## Calibration evidence

The initial 16-phantom-per-regime pilot had loose provisional limits. Both oracle and strong baseline passed. I increased the suite to 24 per regime, used measured pooled errors to set limits and scaled the local ceilings by known noise level. A separate calibration seed {Path('calibration.seed').read_text().strip()} showed a 24.12% local half-maximum margin, so the ceiling moved from 0.00640 to 0.00634 before the independent check. The two final suites use development seed {values('grade.py','SEED')} and fresh seed {Path('unseen.seed').read_text().strip()}. The independent suite changes the root seed only. Each run covers 288 phantoms and 5,184 requested volumes. Duplicates reproduced all 12 regime rows, pooled and worst scores exactly.

For each upper limit L, headroom is 100 × (L − error) / L. Worst scaled denotes the largest regime mean after multiplication by 2.5 divided by that regime's mean fine noise in kPa.

| Lock | Axis | Ceiling | Dev | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|
{metrics}
Every schema and physical gate passed on 288/288 cases per run, including frame tolerance 2e-6, kernel tolerance 3e-6, mean delay tolerance 1e-7, bounds, finiteness and synthesis tolerance 5e-6. All 5,184/5,184 volumes per run passed the positive peak, [0,2] MPa range and 12% peak guard. Discrete gates require zero failures. The pooled and local locks require 5/5 and 60/60 passes respectively.

## Negative controls

| Control | Reward | Evidence |
|---|---:|---|
{results}
The strong baseline shares the full reference tensor pipeline, spectral and multistart robust pilot recovery, inter-band consensus and joint analytic derivatives. It estimates every trigger rotation with ten rounds of graduated Cauchy regression on the intercept and slope, selects minimum robust cost, profiles the nuisance fit from the Jacobian and jointly refines with the pilot signal. It models impulsive contamination with a continuous robust loss. The reference exploits adjacency explicitly. This comparison measures discrimination against that implemented solver. No blind frontier-agent outcome is claimed.

Strong baseline raw means in contract order follow. The last column applies each noise-scaled local ceiling separately.

| Regime | Noise kPa | D | A | F | H | P | Exceeded |
|---|---:|---:|---:|---:|---:|---:|---|
{rows}| Pooled | — | {fmt(s[12])} | D, A, F, H, P |

## Execution audit

The Docker build uses the authorized ARM64 base and the requested dev tag. Each trial used a fresh network-disabled container with --rm, two CPUs, 2800 MiB memory and no GPU. Times include test.sh and Python startup. Peak memory is the container cgroup memory.peak, including both processes. The longest oracle verification has {600/maximum:.1f}× timeout headroom. Timing is an operational check only.

| Run | Seconds | MiB | Reward |
|---|---:|---:|---:|
{timing}
Private build.sh, trial.sh and validate.sh use exported A, T and IMG for these authoring and task directories and the required tag. Use run labels dev1 dev2 fresh3 fresh4 and the four control names. The *.final.log files contain raw measurements. The smoke check passed with the reference. The contract fixes xyz order, center and index origins, normalization, carrier sign, units, ordering, burst wrap and baseline clock, mask equality, phantom weighting, checks and threshold inclusivity. There is no past or future window, frame interpolation or peak-location tie to resolve.
"""
Path('A-REPORT.md').write_text(text)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Dual-volume coordinate attention and conditioned latent propagation','3D focal pressure decoding and coherent array synthesis','Multi-frequency phaseless skull transmission and delay calibration','Burst synchronization and drift rejection'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
