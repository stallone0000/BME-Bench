from pathlib import Path
import json, re, ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
source=(t/'tests/grade.py').read_text()
limits=[ast.literal_eval(re.search('^'+name+r' = np.array\((.*)\)',source,re.M)[1]) for name in ['LIMITS','LOCAL']]
axes=['Absolute RMSE','Insulin response MAE','Food response MAE','Risk','CV (%)','Intervention components']
def parse(name):
    raw=(a/'logs'/name).read_text()
    d={}
    d['s']=raw.splitlines()
    d['time']=sum(x*y for x,y in zip(map(float,re.search(r'real\s+(\d+)m([.\d]+)s',raw).groups()),[60,1]))
    d['reward']=float(next(x for x in d['s'] if x in ['1.0','0.0']))
    d['memory']=int(d['s'][-1])
    d['rows']=[r.split() for r in d['s'] if r.startswith('regime ')]
    if d['rows']:
        assert len(d['rows'])==12
        d['rss']=int(re.search('worker KiB (\\d+)',raw)[1])
        d['scores']=[list(map(float,next(x for x in d['s'] if x.startswith(n)).split()[1:])) for n in ['pooled','maxima']]
    return d
dev,dev2,unseen,unseen2=refs=[parse(f'{s}.{i}') for s in ['dev','unseen'] for i in (1,2)]
controls={n:parse(n+'.final') for n in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']}
assert all(r['reward']==1 and r['time']<=120 for r in refs)
for first,second in [(dev,dev2),(unseen,unseen2)]:
    assert first['rows']==second['rows'] and first['scores']==second['scores']
assert all(r['reward']==0 for r in controls.values())
base=controls['strong_competent_baseline']
failsets=[[axes[i] for i,v in enumerate(map(float,r[2:8])) if v>limits[1][i]] for r in base['rows']]
bad=sum(len(row)>=2 for row in failsets)
assert bad>=4
notes=[]
def add(text):
    notes.append(text)
add("""# Round 0 engineering report

## Execution path

The read-only source links and exact section mapping are in PROVENANCE.md. The pinned repository implements causal intervention and response analysis. Its external patient simulator is separate. This exercise implements the resting adult T1D equations in a local C++ phantom. It evaluates test-time safety under patient shift. It does not train a policy or claim clinical validity.

Each controller runs in a separate CPU process from the verifier and receives only a recorded day followed by sequential observations. Upstream Shield.apply validates clock continuity and dispatches a ForecastRequest through _forecast. A 25-way finite joint logit adjustment then determines the executed dose. Shield.record_action advances history only after a measured outcome. Both editable methods are required. Immutable bridge, model and upstream interface checks run before simulation. The harness uses the original paired response summary for both pure action strata. A detached alternative entry point fails even with working solver code.

The verifier integrates 13 states at one-minute resolution. It couples nonlinear gut transit, plasma/tissue exchange, delayed insulin dynamics, circadian sensitivity and interstitial sensing. Twelve parameter families each contain eight independent patients. They include fast food with slow depot uptake, inverse mismatch, opposing intestinal and gastric rates, high and low sensitivity, lag extremes and phase changes. All see drifting colored noise, compression, missing readings and shifted meal timing. Each suite has 13,824 feedback ticks and 115,200 paired forced paths of 24 samples each. Diagnostic input errors are shared within each grid. Live interventions use exact input amounts. The verifier recomputes the paths and the actual plasma outcomes separately.

The oracle compiles a vectorized batch interface to RK4, fits a constrained physical response from executed history and updates the fit as observations arrive. A robust first fit identifies transient artifacts. Conditional innovations from a smooth plus short-memory covariance separate sensor drift from pharmacodynamics. The same patient state supplies the forecast and a four-hour control objective with asymmetric penalties. Immediate action competes with future bolus timings. Hard feasibility is checked separately. Supplemental food and intervention count carry costs.

## Frozen verification

The final ARM64 image used the designated base with no additional installs. All runs were network-disabled, limited to two CPUs and 3 GiB with no swap allowance above that cap. From the benchmark root, run the private validation script to build the designated tag and invoke fresh disposable containers. The test command records wall time separately from the solver installation. Logs with suffixes dev.1, dev.2, unseen.1, unseen.2 and *.final record the final task. An independent seed (8051997) was reserved until after calibration on development and pilot data. The default seed is 631762. Each pair matched exactly for all printed regimes, bounds, faults, pooled values and maxima. Runtime and memory are diagnostic only.
""")
add('| Run | Reward | test.sh seconds | 600 s multiple | Cgroup peak MiB | Worker max RSS MiB | Plasma range |')
add('|---|---:|---:|---:|---:|---:|---:|')
for label,r in zip(['Development 1','Development 2','Independent 1','Independent 2'],refs):
    low=min(float(x[9]) for x in r['rows'])
    high=max(float(x[10]) for x in r['rows'])
    assert all(x[-1]=='0' for x in r['rows'])
    add(f"| {label} | 1.0 | {r['time']:.3f} | {600/r['time']:.2f}× | {r['memory']/2**20:.1f} | {r['rss']/1024:.1f} | {low}–{high} |")
add("""
Cgroup peak is the kernel's memory.peak in that run. Worker RSS includes shared library pages and has a different accounting basis. All checks used CPU only. Zero gate or safety violations were allowed and zero occurred in all four runs. The binary integration and coverage gates passed in full. No fractional slack applies to such gates.

## Calibration

Headroom is 100 × (limit − value) / limit. Each regional entry is the largest of twelve regime means for that axis. Averages are over episode scores. Smaller is better throughout.

| Lock | Quantity | Limit | Development | Margin | Independent | Margin |
|---|---|---:|---:|---:|---:|---:|""")
for j,label in enumerate(['Pooled','Worst']):
    for i,n in enumerate(axes):
        lim=limits[j][i]
        v,w=[r['scores'][j][i] for r in [dev,unseen]]
        l,h=[100*(1-x/lim) for x in [v,w]]
        add(f'| {label} | {n} | {lim} | {v:.6f} | {l:.2f}% | {w:.6f} | {h:.2f}% |')
add("""
All six pooled axes meet the 15–24% band on both suites. The largest independent margins on the additional per-regime safeguards are 26.65% on bolus response and 27.30% on risk. Both remain below 28%. The development limits were left frozen for the independent run.

## Controls

The untouched workspace fails the forecast hook check. The sidecar control installs the complete numerical baseline under another package and redirects the bridge while leaving both original modules unchanged. The static control uses population physics for forecasts with a separate trend, IOB and announced-meal correction rule. The strong control uses bounded multistart robust nonlinear least squares on the full seven-parameter system, removes repeated sensor samples, refits twice during feedback and uses the same physical grid, safety gates, four-hour objective and delayed bolus competition as the oracle. It is a full numerical controller. It fits raw errors without the oracle's sensor covariance and compression treatment.

| Control | Reward | Pooled RMSE / insulin / food / risk / CV / burden | Result |
|---|---:|---|---|""")
for n,r in controls.items():
    vals=' / '.join(f'{x:.6f}' for x in r['scores'][0]) if 'scores' in r else 'Not scored'
    reason=r['s'][0] if not r['rows'] else 'failed '+', '.join(axes[i] for i,x in enumerate(r['scores'][0]) if x>limits[0][i])
    add(f'| {n} | 0.0 | {vals} | {reason} |')
add(f"""
The strong baseline exceeded at least two regional ceilings in {bad} of 12 regimes. No rejection depended on a timing comparison.

| Regime | RMSE | Insulin | Food | Risk | CV | Burden | Failed local metrics |
|---:|---:|---:|---:|---:|---:|---:|---|""")
for row,failed in zip(base['rows'],failsets):
    add('| '+' | '.join(row[1:8])+' | '+', '.join(failed)+' |')
add("""
## Contract review

The public contract fixes midnight origin, pre-input sampling, post-step safety checks, one-minute projection, executed history, counter rollover, normalized features, scheduled meal overlap and forecast continuation past the end of feedback. Sorted candidate rows and physical score indices are separate. Stable ties, thresholds at equality, rescue precedence, empty lookahead, missing-value behavior and all aggregation denominators are explicit. The smoke script only checks the interface. No hidden cases or diagnostic paths are packaged in the public workspace. The four controls are empirical evidence of discrimination. No external solver trial was performed.
""")
(a/'A-REPORT.md').write_text('\n'.join(notes))
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['causal categorical intervention with executed-action history','13-state nonlinear glucose and insulin kinetics','patient-specific calibration under sensor drift','paired forced-action response and feedback safety'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=bad)
if __name__=='__main__':
    import sys
    if '--status' in sys.argv:
        (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
