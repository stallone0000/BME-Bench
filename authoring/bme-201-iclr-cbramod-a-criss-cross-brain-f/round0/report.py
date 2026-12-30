from pathlib import Path
import json
def read(name):
    lines=Path(name+'.log').read_text().splitlines()
    obj=[json.loads(l) for l in lines if l.startswith('{')]
    return obj[:-1], (obj[-1] if obj else {}), float(lines[-2].split('=')[1]),int(lines[-1].split('=')[1])
trials={key:read(key) for key in ('dev-1','dev-2','fresh-1','fresh-2')}
for key in ['dev','fresh']:
    one,two=(trials[key+'-'+n] for n in ('1','2'))
    assert one[0]==two[0] and len(one[0])==12 and one[1]['pooled']==two[1]['pooled']
    for z in one,two:
        assert z[2]==1 and z[3]<3*2**30 and z[1]['seconds']<120 and all(r['ok'] for r in z[0])
names=['Missing voltage','Within-patch slope','Dipole components','Nuisance contribution','Neural telemetry']
fresh=Path('fresh-seed.txt').read_text().strip()
lines=['''# Round 0 engineering report

## Scope

The experiment measures small changes at a masked EEG reconstruction head. Each recording has its own seeded, frozen two-layer instrument. These are random calibration weights. There is no pretrained decoding claim or dependence on training data. The 200 Hz time and spectral paths, depthwise position operator, parallel spatial and temporal attention blocks and reconstruction projection form the actual differentiable sensor. The fitted signals are oriented current dipoles with transient drives in a homogeneous volume conductor. The unknown quantities include correlated neural activities, eye and muscle coefficients and persistent readout faults. A current dipole's three basis fields use individually normalized coordinates. The scoring target excludes both background and artifacts.

The code source and paper mapping are in PROVENANCE.md. The complete cleaned instrument was checked against the read-only upstream model on the same seeded 16-lead, 5 s tensor. State tensors matched, and maximum absolute differences in forward output and masked readout input gradient were both zero (parity.py, parity.log). The verifier loads protected prefixes by SHA-256, evaluates an independent full reverse pass, and receives fixed-size tensors from the submitted methods in a separate interpreter. Its reconstruction is scored against the true transfer matrix. Without both extension points even an accurate independent decoder cannot submit a result. The worker interface is an engineering integrity check, not a hardened security sandbox.

The contract pins the trigger clock, lead order, µV normalization, masks, padding, evaluation state, magnitude derivative at zero, complete-record access, line/output order, slope endpoints, residual ties and pre-rounding comparisons. It exposes no hidden fixture or solver procedure. Only smoke.py exercises the public interface. The single smoke passed with the solution installed.

## Reference and calibration

The solution evaluates blocked reverse derivatives through the two class extensions. It removes known nuisance fields, identifies contaminated readout coordinates and tests candidate orientation subspaces against the observed signal subspace. It revisits close sites by comparing explained power across all trials. A joint variable-projection fit updates tangents on orientation spheres, then estimates drives and nuisance coefficients. There is no use of hidden seeds or case identity in this solver.

In early experiments three-start regression matched the solution with about 24 concurrent events. Increasing simultaneous activity and common drive made support recovery materially harder. A nearby-site error on the original solution motivated the replacement test. At least eight live leads per second prevent pathological orientation conditioning. The final 12 records vary montage, rhythmic background, lead loss, transient field geometry, shared drive, ocular and muscle activity, source depth, line contamination and sensor count. They span 14–19 electrodes, 4–6 seconds, 35–42 simultaneous candidate activations, 8–11 faulty lines and 224 repeats each. Device calibration, waveforms, dipoles, corruption and noise are regenerated for every seed.

The scorer expresses errors in local noise units, using the inverse sensitivity on the healthy rank-one tangent. The private evaluator factors this covariance without constructing the full trial Jacobian. metric-audit.py cross-checked it with an explicit full-rank 28-column Jacobian and direct pseudoinverse. All five ratios agreed within 5.56e-17.

## Numerical gates

Headroom is 100 × (limit − value) / limit. The first line per metric is its recording mean and the second its maximum. Both locks are binding. Separate schema, tolerance and physical guardrails are absolute requirements.

| Quantity | Limit | Development | Margin | Independent | Margin |
|---|---:|---:|---:|---:|---:|''']
def add(s): lines.append(s)
for j,n in enumerate(names):
    for pooled,limit in [(True,1.22),(False,1.29)]:
        row=f'| {n} {"mean" if pooled else "max"} | {limit} |'
        for k in ('dev-1','fresh-1'):
            z=trials[k]
            val=z[1]['pooled'][j] if pooled else max(r['values'][j] for r in z[0])
            margin=100*(1-val/limit)
            assert 15<=margin<=24
            row+=f' {val:.6f} | {margin:.2f}% |'
        add(row)
add('''
## Exact checks and guardrails

The absolute requirements below are not tradeoff metrics. The final column pair shows worst values or totals over the suite. For numeric ceilings the percentage is the unused fraction. Exact discrete checks allow zero misses.

| Check | Requirement | Development | Independent |
|---|---:|---:|---:|''')
bounds=[]
for key,seed in [('dev-1','79427'),('fresh-1',fresh)]:
    b=[json.loads(l) for l in Path('bounds-'+seed+'.log').read_text().splitlines()]
    assert len(b)==12 and all(r['correct'] and r['gap']>1 for r in b)
    for row,src in zip(b,trials[key][0]):
        row.update(cot=src['cal'][0],transfer=src['cal'][1])
    bounds.append(b)
for name,field,cap in [('Encoder relative error','cot',3e-5),('Response relative error','transfer',3e-5),
      ('Second / first singular value','rank',1e-6),('Absolute neural coefficient','source',25),
      ('Absolute nuisance coefficient','nuisance',40),('Absolute missing µV','peak',100)]:
    vals=[max(v[field] for v in z) for z in bounds]
    add(f'| {name} | ≤ {cap} | '+ ' | '.join(f'{v:.5g} ({100*(1-v/cap):.2f}%)' for v in vals)+' |')
for name,key in [('Recovered active groups','sites'),('Fault rows','faults')]:
    tot=sum(z[key] for z in bounds[0])
    add(f'| {name} | {tot} | {tot}/{tot} | {tot}/{tot} |')
add('| Schema, rank and safety | 12 | 12/12 | 12/12 |')
add('')
add('Separate raw waveform audit (invariants.py) gave worst relative missing-voltage errors of '+' and '.join(f"{100*max(v['relative'] for v in z):.3f}%" for z in bounds)+' on the two suites respectively. Correct active identities were checked here in addition to the scored count.')
add('''
## Clean offline Docker runs

Built bmebench-a-bme-201-iclr-cbramod-a-criss-cross-brain-f:dev from the authorized arm64 image. run.sh mounts tests and solution read-only and executes the shell entry points in a new container per trial, with networking disabled, two CPUs, thread variables set to two and a 3 GiB cgroup cap. The oracle and verifier use CPU only. No GPU allocation, downloads or additional installations. Times are from the verifier's main routine including worker startup. Peak bytes come from memory.peak for the full container. The Harbor CLI was not used.

| Trial | Reward | Seconds | 600 s factor | Peak GiB |
|---|---:|---:|---:|---:|''')
for name,(rows,obj,reward,peak) in trials.items():
    sec=obj['seconds']
    add(f'| {name} | {reward} | {sec:.3f} | {600/sec:.1f}× | {peak/2**30:.3f} |')
add(f'''
Development seed 79427 and independent seed {fresh}. The second suite changes only the root seed via fresh.py mounted in place of verify.py. The independent seed was drawn after locking the implementation and thresholds. The two consecutive runs of each suite have exactly equal per-record diagnostics and pooled values. Raw evidence is in the corresponding .log files.

## Mechanical controls

All four controls were installed from a-controls/ and run under the same device, case generator and reward script. Each log is named for the control. The first two fail before numerical scoring.

| Submission | Reward | Regimes failing | Mean voltage | Mean slope | Mean source | Mean nuisance | Mean telemetry |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for name in ('nop','standalone_bypass','decoupled_or_static','strong_competent_baseline'):
    rows,obj,reward,peak=read(name)
    assert reward==0
    summary=' | '.join(f'{v:.6f}' for v in obj['pooled']) if rows else '— | — | — | — | —'
    fail=sum(not row['ok'] for row in rows) if rows else 'interface'
    add(f'| {name} | {reward} | {fail} | {summary} |')
add('''
* nop leaves the integration stubs untouched.
* standalone_bypass installs a functional independent inverse for pre-calibrated array exports, without integrating the instrument. The encoder method remains unimplemented.
* decoupled_or_static computes the true derivatives, solves a regularized minimum-norm inverse and truncates each block to rank one before selecting the strongest S. It omits joint fault recovery and orientation optimization.
* strong_competent_baseline uses the same calibrated derivatives, projects out nuisance activity, and jointly selects fault rows and oriented dipoles by simultaneous residual reduction. It runs interleaved, fault-first and source-first orders, cyclic replacement, joint damped orientation refinement with line search, amplitude bounds and nuisance refitting. The best residual wins. This control can solve several regimes to essentially the same precision as the oracle.

| Index | Stress | Voltage | Slope | Source | Nuisance | Telemetry | Hard checks | Result |
|---:|---|---:|---:|---:|---:|---:|---|---|''')
regimes=['frontal dropout and blink','late dropout','left field loss','alternating gaps','drift with shared drive','right loss and muscle','blink with deeper sources','muscle with seven nuisances','drift and shallow sources','short late dropout','long left field loss','alternating gaps with high correlation']
bad=0
for r,description in zip(rows,regimes):
    bad+=int(sum(v>1.29 for v in r['values'])>=2)
    add(f"| {r['case']} | {description} | "+' | '.join(f'{v:.5f}' for v in r['values'])+f" | {'pass' if r['safe'] else 'fail'} | {'pass' if r['ok'] else 'fail'} |")
assert bad>=4
add(f'''
The strongest control exceeds two or more numerical ceilings in {bad}/12 regimes, even before considering hard violations. This is mechanical discrimination evidence. No blind frontier-agent trial was run. The GPU flag in the seed was waived under the CPU exception based on measured runtime. The full copyright notice remains in the private test bundle. Public hashes are in PUBLIC-HANDOFF.md.''')
Path('A-REPORT.md').write_text('\n'.join(lines)+'\n')
spec=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=spec['task_id'],subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['masked time-frequency EEG patch encoding','depthwise positional convolution and two-axis attention sensitivity','oriented dipole and nuisance separation from corrupted differential measurements','withheld EEG voltage and slope reconstruction'],wrong_controls_failed=4,strong_baseline_failed_regimes=bad)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
