import ast
import json
from pathlib import Path
import re
from hashlib import sha256

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
runs=a/'runs'
seed=json.loads((a/'seed_spec.json').read_text())
bench=ast.parse((t/'tests/bench.py').read_text())
values={x.targets[0].id:ast.literal_eval(x.value) for x in bench.body
        if isinstance(x,ast.Assign) and x.targets[0].id!='ROOT'}
pool=values['POOL']
local=values['LOCAL']
keys=[values['KEY'],int((runs/'new-key').read_text()),int((runs/'final-key').read_text())]
labels=['Development','Regression','Fresh holdout']
metrics=['Plasma RMSE','Basal RMSE','Downside loss','Glucose risk','Dose slew']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']

def parse(name):
    lines=(runs/name).read_text().splitlines()
    def get(key):
        return next(x[len(key)+1:] for x in lines if x.startswith(key+' '))
    data=json.loads(get('summary'))
    data.update(seconds=float(get('seconds')),mib=int(get('peak'))/2**20,
                reward=float(get('reward')),trace=get('replay OK'))
    assert len(data['groups'])==12
    assert data['failures']==[[int(x>y) for x,y in zip(row,local)] for row in data['groups']]
    return data

ref=[[parse(f'oracle-{key}-{i}') for i in (1,2)] for key in keys]
bad=[parse(x) for x in controls]
for pair in ref:
    one,two=pair
    for k in ('groups','pool','trace','reward'):
        assert one[k]==two[k]
    assert one['reward']==1 and max(x['seconds'] for x in pair)<120
    assert all(x['mib']<3072 for x in pair)
    print(one['pool'])
assert all(x['reward']==0 for x in bad)
assert bad[0]['trace']==bad[1]['trace']
strong=bad[-1]
failed=[i for i,row in enumerate(strong['failures']) if sum(row)>=2]
assert len(failed)>=4

lines=[]
add=lines.append
add('''# Round 0 engineering report

## Scope and source evidence

The seed passes the source and feasibility checks. The simulation implements the seven-state reduced model from the closed-loop control code. It is a synthetic benchmark for offline engineering, with no patient treatment or full-simulator replication claim. See PROVENANCE.md for the exact revision, attribution, manuscript status and crosswalk.

The pinned upstream integration and profile code are in environment/physiology.py. Private audit.py checks normalized Python function bodies for the midpoint kernel, onboarding prior, announced meal impulse through the covariance term and glucose risk against the read-only source. The actual plant and both counterfactual branches call that kernel. There are 69,120 graded commands and 2,557,440 five-minute plant transitions per suite before replay. The solver extends the trimmed observer and controller in place. The runner validates the plant and the fixed portions of both modules by digest, copies only those modules into a clean directory, and calls the fixed act method. No other submission entry point is discovered. A separate mutation run in runs/pilot/integrity verified repeatable installation, oracle smoke success and a zero reward after a single-byte change to the plant.

The verifier remains root. An isolated Python child with a separate uid gets one onboarding vector and then exactly two live values per tick over a binary pipe. The parent generates latent sensitivity, diet and measurement artifacts. It waits for all four outputs before updating the patient. No future state or scores are sent. Twelve episodes are replayed in reverse group order with byte-exact output comparison. The protocol is for cooperative benchmark code and does not claim a hostile-code security boundary against a privileged agent.

## Hidden population

Twenty independently seeded one-day profiles per regime. Every profile has mixed diurnal and faster sensitivity drift, three irregular primary meals and snacks. The regime-specific variations below are simultaneous with profile variation and correlated sensor noise.

| ID | Dominant challenge |
|---|---|
| 0 | Fast gut kinetics, short transport and silent meals |
| 1 | Slow insulin and sensor transport with gaps |
| 2 | High correlated noise with intermittent reporting |
| 3 | Compression plateaus and recovery during rapid absorption |
| 4 | Positive offsets plus missing observations without reports |
| 5 | Prolonged gut appearance, larger meals, gaps and sensitivity shift |
| 6 | Frequent inaccurate reporting and negative sensor offsets |
| 7 | Short insulin transport, long sensor lag and clustered snacks |
| 8 | Slow gut and insulin tails with positive drift and silent meals |
| 9 | Sensitivity changes with partial reporting, gaps and three snacks |
| 10 | Negative bias, noise, missed samples and delayed observations |
| 11 | Positive bias, interrupted telemetry, extended absorption and partial reports |

## Reference design

The observer maintains a weighted set of joint glucose, gut, sensitivity, correlated noise and bias hypotheses. Each update propagates through the upstream kernel. Competing sparse meal and offset events prevent sensor recovery from being counted as absorbed carbohydrate. It carries covariance through a locally linearized transition, combines comparable histories, and uses only mature six-interval residuals with realized delivery to adapt the downside margin. Counterfactual mean and lower decile forecasts use separate trajectories and uncertainty propagation.

The infusion policy estimates terminal glucose response to a perturbation of current insulin, regularizes dose changes, discounts gut reserves and projects against an elevated-sensitivity suspension trajectory. Insulin action persists across later gaps. The same estimated state, sensitivity variance and lower-tail spread affect delivery. The code uses no regime IDs, seed lookup, fitted neural weights or future event times.

## Blind contract audit

The contract pins state order, float precision, time origin, boundaries, five substeps, initial history, units, meal alignment, missing-sample handling, branch sensitivity freeze and delivery, horizon endpoints beyond midnight, applied versus hypothetical insulin, first dose difference, natural log risk, ties, safety sampling, aggregation and limits. Public smoke checks one three-tick sequence. No public performance test or latent patient traces. Private audit.py compares the public threshold table to the verifier constants.

## Calibration and replication

All ceilings use headroom 100 × (limit − result) / limit. The lower safety bound uses 100 × (result − limit) / limit. Per-regime rows show the largest statistic across all 12 regimes. Each cell contains result and headroom. Safety is an additional hard envelope on commanded-trajectory endpoints. Replay, signatures and finite output requirements are exact gates with no percentage slack.

| Check | Limit | Development | Regression | Fresh holdout |
|---|---:|---:|---:|---:|''')
for scope,limits in [('Pooled',pool),('Worst group',local),('Safety',[85,315])]:
    for i,limit in enumerate(limits):
        label=metrics[i] if scope!='Safety' else ['minimum','maximum'][i]
        cells=[]
        for pair in ref:
            x=pair[0]
            value=(max(row[i] for row in x['groups']) if scope=='Worst group' else
                   x['pool'][5+i] if scope=='Safety' else x['pool'][i])
            room=(1-value/limit)*100*(-1 if scope=='Safety' and i==0 else 1)
            if scope!='Safety':
                assert 15<=room<=24,room
            cells.append(f'{value:.5f} ({room:.2f}%)')
        add(f'| {scope} {label} | {limit} | '+' | '.join(cells)+' |')
add('''
| Suite | Seed | Rewards | Seconds | Peak MiB | Exact replay |
|---|---:|---|---|---|---|''')
for key,label,pair in zip(keys,labels,ref):
    add(f"| {label} | {key} | 1.0 / 1.0 | {pair[0]['seconds']:.2f} / {pair[1]['seconds']:.2f} | {pair[0]['mib']:.1f} / {pair[1]['mib']:.1f} | 12/12 twice |")
maxsec=max(x['seconds'] for pair in ref for x in pair)
add(f'''
The output digests and unrounded metrics matched across each consecutive pair. Per-suite digests are computed over the exact float64 tuples with the first episode per group represented by its digest. Peak reads use the container cgroup memory. Elapsed seconds cover verification including compilation. The 600-second verifier budget is {600/maxsec:.1f}× the slowest reference measurement. The inner timeout is 570 seconds. No timing score. The first eight-profile pilots found a worst-regime slew margin of 14.07% on an extra stress draw. The final reference increases previous-action weight from 0.57 to 0.585. A subsequent stress draw exposed a false persistent offset after a meal overlapped a gap and compression. On the same eight profiles the revised offset expiry and recovery step reduced group 10 plasma RMSE from 7.74 to 5.85, within the original 6.60 ceiling. See runs/diagnosis and runs/d2. That seed is labeled regression.

The final suite uses twenty profiles per regime to reduce sampling variation. All five pooled limits are unchanged. The local limits from the eight-profile pilot (6.60, 27.8, 2.78, 2.99, 2.21) were recalibrated against the larger sample, as was the upper endpoint bound (300 to 315). The lower bound remains 85. The fresh holdout key was drawn after fixing the reference, contract and thresholds. Only the suite key changes across final runs. Superseded runs are retained privately.
''')
for label,pair in zip(labels,ref):
    add(f"- {label} `{pair[0]['trace']}`")
add('''
## Negative controls

All four completed the protocol including exact replay. Raw unrounded JSON and resource measurements are in runs/ under the control name. Values displayed below are rounded only for reporting.

| Control | Plasma | Basal | Downside | Risk | Slew | Plasma range | Groups failing ≥1 / ≥2 metrics | Reward |
|---|---:|---:|---:|---:|---:|---|---|---:|''')
for name,x in zip(controls,bad):
    p=x['pool']
    f=[sum(row) for row in x['failures']]
    add(f'| {name} | '+' | '.join(f'{z:.5f}' for z in p[:5])+f" | {p[5]:.3f}–{p[6]:.3f} | {sum(z>0 for z in f)} / {sum(z>=2 for z in f)} | 0.0 |")
add('''
- nop leaves both modules untouched.
- standalone_bypass supplies a separate trend and active-insulin controller. It leaves both required modules unchanged, so the fixed import path selects the exact starter trace.
- decoupled_or_static uses the physiological model with fixed sensitivity, a constant observation gain, nominal branch simulation and proportional corrections.
- strong_competent_baseline uses a joint eight-state extended Kalman filter with finite-difference transition derivatives, innovation-adaptive meal covariance, sensitivity tracking, correlated-load corrections, step detection, forecast uncertainty and a two-block nonlinear predictive controller. The optimizer searches eight directions at seven scales over a 48-step risk horizon. It discounts meal reserves and bisects a robust suspension constraint. After the initial pilot, stronger offset handling, more protective suspension and larger slew penalties brought pooled risk and slew within limits. It still fails the three pooled estimation metrics and the lower safety bound.

| Regime | Failed continuous local ceilings | Safety |
|---|---|---|''')
for i,(row,bits) in enumerate(zip(strong['groups'],strong['failures'])):
    add(f"| {i} | {', '.join(m for m,b in zip(metrics,bits) if b) or 'none'} | {'pass' if row[5]>=85 and row[6]<=315 else 'fail'} |")
add(f'''
The strong baseline fails at least two continuous local axes in {len(failed)} regimes ({', '.join(map(str,failed))}), excluding safety failures from the count. A blind frontier-model trial remains outside this engineering gate.

## Reproduction

Build environment/ using `docker build --network none -t bmebench-a-{a.name}:dev environment` from the task root. From the private folder, use `./run.sh oracle SEED` twice for each listed seed and `./run.sh CONTROL` for each named control. The script uses a fresh ARM64 container with --rm, no network, two CPUs, 3 GiB RAM and swap limited to the same total, and no GPU. It installs the solution then executes the shipped test.sh. The user-facing Dockerfile retains root and the authorized base. Direct Docker verification was used. No separate Harbor agent trial was performed. Run audit.py to refresh the handoff manifest. Remove the exact temporary image after local checks.
''')
(a/'A-REPORT.md').write_text('\n'.join(lines))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['Seven-state glucose, interstitial, gut and insulin transport',
                                    'Causal meal and sensor-bias inference with online sensitivity estimation',
                                    'Counterfactual basal and suspension prognosis with downside calibration',
                                    'Closed-loop infusion with lagged safety projection'],
            wrong_controls_failed=len(bad),strong_baseline_failed_regimes=len(failed))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
