"""Recheck the Docker receipts against the public scoring table and write the handoff."""
import ast, hashlib, json, math, subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
a=d.parent
task=a.parents[1]/'tasks'/a.name
logs=d/'logs'
for base,manifest in [(task,'freeze.sha256'),(a/'a-controls','control.sha256')]:
    subprocess.run(['sha256sum','--quiet','--check',d/manifest],cwd=base,check=True)
def receipt(name):
    root=logs/name
    start,end,peak=map(float,(root/'time').read_text().split())
    result=json.loads((root/'results.json').read_text())
    return result,float((root/'reward.txt').read_text()),end-start,peak/2**20
def records(name):
    return receipt(name)[0]['cases']
oracle=['oracle-dev-gate','oracle-dev-repeat','oracle-fresh-gate','oracle-fresh-repeat']
neg=['r0_winner-gate','strong_competent_baseline-gate','decoupled_or_static-gate',
     'standalone_bypass-gate','nop-gate','strong_competent_baseline-fresh','decoupled_or_static-fresh']
axes='geometry flux uptake pressure radial hoop'.split()
rows=(task/'environment/CONTRACT.md').read_text().split('| Statistic |')[1].splitlines()[2:7]
table=[line.strip(' |').split(' | ') for line in rows]
limits=[list(map(float,row[1:])) for row in table]
names=[row[0].split()[0] for row in table]
source=ast.parse((task/'tests/bench.py').read_text())
for node in source.body:
    if isinstance(node,ast.Assign):
        key=node.targets[0].id
        if key in ('mean_cap','cap'):
            assert ast.literal_eval(node.value.args[0])==(limits[0] if key=='mean_cap' else limits[1:])
        if key=='families':
            assert ast.literal_eval(node.value)==names[1:]
assert receipt('archive')[1]==1
assert hashlib.sha256((logs/'archive/results.json').read_bytes()).hexdigest()=='8eda3dfe1ab0fb730a2007a3b90fec34d4f854f060b6fe84669667374dc61825'
for case,prior in zip(oracle,['oracle-dev','oracle-dev2','oracle-fresh','oracle-fresh']):
    assert records(case)==records(prior)
results={}
metrics={}
for trial in oracle+neg:
    result,reward,seconds,mib=receipt(trial)
    r=result['cases']
    assert len(r)==14 and reward==float(trial in oracle)
    failed=sum(result['families'][name]['fail']>0 for name in names[1:])
    if trial in neg:
        assert failed==4,(trial,failed)
    results[trial]=[reward,result['counts']['pass'],failed,seconds,mib]
    if trial.startswith(('nop','standalone')):
        assert all('equilibrium bridge rejected hold' in z['error'] for z in r[:8])
        continue
    for i,z in enumerate(r[:8]):
        assert z['family']==names[i//2+1]
        assert z['failed']==[k for k,c in zip(axes,limits[i//2+1]) if z['scores'][k]>c]
        assert z['pass']==(not z['failed'])
    stats=[[sum(z['scores'][k] for z in r[:8])/8 for k in axes]]
    for j in range(4):
        stats.append([max(z['scores'][k] for z in r[2*j:2*j+2]) for k in axes])
    for j,z in enumerate(r[8:]):
        assert math.isclose(z['value'],stats[0][j],rel_tol=1e-12)
        assert z['pass']==(z['value']<=limits[0][j])
    metrics[trial]=stats
assert all(len(z['failed'])==6 for z in records(neg[0])[:8])
assert metrics[oracle[0]]==metrics[oracle[1]] and metrics[oracle[2]]==metrics[oracle[3]]
slow=max(results[k][3] for k in oracle)
assert slow*4<=565,slow
evidence=json.loads((logs/'audit.json').read_text())
assert len(evidence)==16
delta=[-r['washout_flux_change']*100 for r in evidence]
fresh=int((d/'fresh.seed').read_text())
lines=['''# Role A · arterial perfusion · round 1

**Ready for independent verification.** The original submission earned 1.0 on the archive and 0.0 here. It returned valid numerical states for all eight specimens. Every one of the 48 specimen-axis comparisons and all six pooled means failed. No timeout, shape rejection or code fingerprint was used.

## Recovery and scope

The working-tree artifact was absent. I recovered the submitted files by replaying the source edits in the recorded trajectory. See `a-controls/r0_winner/README.md` and `r1/recover.py`. The original archived verifier JSON and the first Docker replay were byte-identical, including all original scores. Both SHA-256 digests were `8eda3dfe1ab0fb730a2007a3b90fec34d4f854f060b6fe84669667374dc61825`. Subsequent sampled memory values may differ. The two original sources are unmodified in the control. The eight-value option selects documented nominal kinetics. The static control below tests the stronger case of fitting actual kinetics before transferring the mechanics separately.

The paper, official source and file mapping are recorded in PROVENANCE.md. The fixed element kernels still govern every equilibrium. The verified checkout remains at `c5856f98806a100fda3f9341c27cb55d18b21f74`. Binding and feedback are synthetic extensions for a bench experiment. No claims of transient clinical validation are made.

## What changed

There are eight specimens, two per kinetic regime. Each combines the untreated sweep affected by clock interference with a second 14-hold conditioning assay. The detector supplies eight filtered flow and effluent pairs with two faulty pairs, unknown offsets, unknown memory and uncertain injector delay. Unobserved holds move tracer. A separate 16-hold protocol tests the effective parameters on a fresh matched wall. The commands are known, so identification is offline. State propagation follows the physical order.

An equal-reference-area partition moves with the displacement field. Free amounts carry over through changes in pore volume. Each compartment's implicit binding and outflow balance determines the next inventory and supply to its neighbor. Occupancy changes permeability, moduli and pre-stretch. The trusted driver initiates a new equilibrium for each hold, audits the returned state and advances its own inventory using that actual result. Each prefix must conserve tracer and solid, preserve orientation and obey the saturation, pressure, endpoint and residual checks. The n and 2n comparison histories advance separately. The mesh ratios use geometry, flux, uptake and effluent, pore pressure, radial stress and hoop stress.

The oracle uses the supplied assembly, local tangents, robust pressure and clock inversion, joint material and kinetic refinement after projecting out the untreated nuisance variables, and a smoothed maximum of six normalized trajectory discrepancies. It does not use the regime label, hidden seed, design table or reference code. Development caught a high-leverage detector error on seed 223672. Alternative omission pairs and arrival times are compared when the first fit is inconsistent.
''']
lines.append(f'''## Evidence and reproducibility

The dev base seed is 418351. Seeds 223672 and 782004 were also used in development. After freezing the numerical task I drew {fresh} independently for validation. Specimen i uses the base plus i. The validation draw changes geometry, material, binding rates, sensitivity, clocks, acquisition errors, assay commands and sensor effects, validation pressures and durations within fixed physical design families. It does not test a new constitutive law. The only post-draw verifier revision distinguishes an equilibrium rejection from an empty worker response. Both frozen manifests are retained. The scoring table, input generator, reference and oracle stayed fixed. All four final oracle trials matched their corresponding earlier case records exactly.

The receipts are each trial directory’s results.json, reward.txt and time under r1/logs. After the repeats and extra fresh controls completed, an overlapping launch queued the same four jobs again. I stopped the redundant containers before they wrote receipts. Their empty console captures are excluded. No stopped job contributes to these measurements.

The audit in `r1/logs/audit.json` covers all 16 specimens from both suites. Across n and 2n the largest independent oracle versus reference discrepancy divided by the corresponding mesh discrepancy was {max(z['max_disagreement_ratio'] for z in evidence):.3g}. The smallest raw denominator was {min(z['min_denominator'] for z in evidence):.3g}. No floor was active. At the last zero-inlet hold, flow after earlier pulses was {min(delta):.2f}% to {max(delta):.2f}% lower than in a zero-tracer replay at identical pressures and durations. Both regions retained tracer.

Verification ran on linux/arm64 in Docker with two CPUs, 4096 MiB, no network and no GPU. Times include both clean builds, reference generation and scoring. Peak MiB is the container cgroup peak. The slowest final oracle took {slow:.3f} s for **{565/slow:.2f}×** margin inside 565 s, or {600/slow:.2f}× against the outer 600 s. The 3 GiB worker RSS check is sampled and can miss short spikes. The public smoke confirms the interface and reports the unsolved starter. The installed solution returns a 2 by 9 state array.

| Docker trial | Reward | Passed of 14 | Failed regimes | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|''')
for k,(reward,passes,failed,secs,mib) in results.items():
    lines.append(f'| {k} | {reward:.1f} | {passes} | {failed} | {secs:.3f} | {mib:.2f} |')
lines.append('''
Each of the first eight verifier rows enforces all six local ceilings, equivalent to testing the maximum in each pair. The other six rows enforce pooled means. The strong baseline shares the coupled inverse and the full history model. It fits a normalized least-squares mesh correction over all ten continuous directions with three nonlinear residual evaluations. Its pooled flux misses the limit. The static control uses the same joint inverse with a separate untreated six-field mesh transfer and fixed assay rates. Its pooled uptake misses the limit. Both pass five of six pooled axes on dev. The standalone control estimates thin-wall compliance and Darcy filtration and attempts approximate C++ states. The nop leaves the starter untouched. The bridge rejects the first hold for both.

| Dev specimen | Regime | Strong misses | Static misses |
|---|---|---|---|''')
for x,y in zip(records(neg[1])[:8],records(neg[2])[:8]):
    lines.append(f"| {x['specimen']} | {x['family']} | {', '.join(x['failed']) or 'none'} | {', '.join(y['failed']) or 'none'} |")
lines.append('''
## Continuous checks

Headroom is 100 × (1 − score / ceiling) on each pooled mean and each regime maximum. Checks use unrounded values. The table displays rounded results. The physical tolerances are feasibility checks.

| Statistic | Axis | Ceiling | Dev | Fresh | Dev margin % | Fresh margin % |
|---|---|---:|---:|---:|---:|---:|''')
margins=[]
for i,name in enumerate(names):
    for j,axis in enumerate(axes):
        cap=limits[i][j]
        dev,fresh_value=(metrics[oracle[k]][i][j] for k in [0,2])
        h1,h2=[100*(1-v/cap) for v in [dev,fresh_value]]
        margins.extend([h1,h2])
        lines.append(f'| {name} | {axis} | {cap} | {dev:.7f} | {fresh_value:.7f} | {h1:.2f} | {h2:.2f} |')
assert min(margins)>=15 and max(margins)<=24
lines.append('''
## Replay

Run from the private authoring directory. The archive receipt is preserved separately. The replay script checks the frozen task, stages read-only inputs and only changes the fresh seed in a container copy. The public hash list is in PUBLIC-HANDOFF.md. The private solution retains the upstream MIT notice. The previous B and C reports cover Round 0 only.

```bash
./r1/run.sh build
./r1/smoke.sh
./r1/gate.sh
./r1/probe.sh build
./r1/probe.sh audit >r1/logs/audit.json
python3 r1/report.py
docker rmi -f bmebench-a-bme-121-biomechanics-a-biphasic-modeling-f:r1 || true
```''')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=json.loads((d/'archive/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=4,
    dev_seed=418351,fresh_seed=fresh,oracle_rewards=[results[k][0] for k in oracle],
    r0_winner_reward=results[neg[0]][0],r0_archive_reward=1.,
    control_rewards={k.split('-')[0]:results[k][0] for k in neg[:5]},
    continuous_checks_per_suite=30,headroom_percent=[min(margins),max(margins)],
    slowest_oracle_sec=slow,runtime_headroom_factor=565/slow,report='A-REPORT.md',
    receipts='r1/logs',image='bmebench-a-'+a.name+':r1')
status['real_system_mechanisms']+=['irreversible two-region capture in moving pore volumes',
    'filtered outlet assay with delayed inlet','prefix tracer mass balance and occupancy feedback']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(min(margins),max(margins),slow)
