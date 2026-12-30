from metrics import *
import datetime as dt
a=root.parent
native=Path((root/'native-path').read_text().strip())
trial=next(native.glob('*/result.json'))
native_data=json.loads(trial.read_text())
assert native_data['exception_info'] is None
assert native_data['verifier_result']['rewards']['reward']==1
timing=native_data['verifier']
elapsed=(dt.datetime.fromisoformat(timing['finished_at'])-dt.datetime.fromisoformat(timing['started_at'])).total_seconds()
verified=json.loads((trial.parent/'verifier/results.json').read_text())
assert verified['cases']==get('dev1')[0]
axes='Geometry Flux Porosity Pressure Radial Hoop'.split()
s=['''# Arterial mesh transfer repair

The old oracle left clock interference in the material residual. The original verifier also accepted the reviewer’s trimmed harmonic fit. This revision requires effective production parameters for a refined target. Source attribution and mapping are in PROVENANCE.md.

## Execution and independence

The supplied C++ assembler evaluates the moving-wall weak balance, pressure closure and endpoint equations. Its two quadrature points use anisotropic skeleton stresses, elastic-volume porosity and strain-dependent permeability. The oracle differentiates element contributions locally and assembles the three global columns separately. A line search rejects inverted walls. The Python fit screens both pre-stretch modes, projects out load sensitivities to rank missing-registration sets, and jointly fits the pressure coordinates, scale drift, shared clock curvature, frequency, amplitude and channel phases. It then balances six coarse-to-fine errors with a local sensitivity model in log material coordinates.

The grader copies only the hashed sources and two submissions. It compiles separate libraries. A clean process estimates the material and exits before the bridge sweeps the production mesh. A separate trusted solve generates both uncorrected and doubled-resolution responses. Each validation state is reassembled and checked for force, pressure, endpoint closure, signed flux, orientation, bounds on fluid fraction, positive pressure drops, mid-wall consistency and solid area. Cell indices match by fractional wall depth, including the second interpolation in the constitutive kernel. No candidate-supplied scores enter grading. A dedicated unprivileged UID avoids interference from unrelated processes sharing the host nobody account. The public smoke has two frames and no accuracy labels.

Six fixture families each exercise two distinct transverse couplings, giving twelve regimes. They cover low and high band loss, rapid and slow acquisition, and thin and thick walls. Each has 15 calibration frames and eight exact validation pressures. The synthetic interference is a drifting sinusoid. Jitter is reduced from 0.015 to 0.00004 scales because mesh discrepancies are much smaller than acquisition artefacts. This is a controlled numerical experiment, not a claim about clinical instrument precision.

Both runs use the same design strata with fixed phantom centers, mesh counts and coupling assignments. Development seeds 121370–121381 and independent seeds 487203–487214 redraw radii, thicknesses, seven material coordinates, pressure ramps, acquisition artefacts, central periods, phases, curvature, offsets and missing cells. The fresh suite measures within-stratum generalization. No seeds were selected based on passing scores. The ceilings were frozen before the fresh run.

## Accuracy

Each result is the mean absolute or relative discrepancy to the refined target divided by the corresponding uncorrected mesh discrepancy, floored at 1e−12. One means parity. Geometry, flux and porosity require improvements even on individual specimens. Pressure and stresses limit the cost of those improvements. Margin is 100 × (1 − statistic / ceiling). The maximum is over specimen scores, after normalization.

| Axis | Statistic | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for i,axis in enumerate(axes):
    for k,stat in enumerate(['Mean','Maximum']):
        b=limits[k][i]
        u,v=[get(d)[2+k][i] for d in ['dev1','fresh1']]
        assert all(18<=100*(1-x/b)<=24 for x in (u,v))
        s.append(f'| {axis} | {stat} | {b:g} | {u:.8f} | {100*(1-u/b):.2f}% | {v:.8f} | {100*(1-v/b):.2f}% |')
s.append('''
## Docker and Harbor

Docker used the approved CPU base, two cores, a 3 GiB hard limit, no network and automatic removal. The memory column is sampled aggregate RSS and may double count shared pages or miss short peaks. The hard limit applies independently. Each completed sweep has 96 production states. Each run has 12 all-or-nothing specimen checks and six required means. A missing specimen invalidates all means.

| Run | Pass | Fail | Failed specimens | Failed means | Reward | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
controls={'nop':'nop','standalone':'standalone_bypass','static':'decoupled_or_static','reviewer':'strong_competent_baseline','fullclock':'chirp','response':'response_fit'}
times=[elapsed]
for d in ['dev1','dev2','fresh1','fresh2','original',*controls]:
    rows,vals,mean,mx,report=get(d)
    counts=report['counts']
    t=int((root/d/'seconds').read_text())
    reward=float((root/d/'reward.txt').read_text())
    assert len(rows)==18 and reward==(0 if d in controls else 1)
    if d not in controls:times.append(t)
    if d in ('dev2','fresh2'):assert rows==get(d[:-1]+'1')[0]
    nf=sum(not r['pass'] for r in rows[:12])
    s.append(f"| {controls.get(d,d)} | {counts['pass']} | {counts['fail']} | {nf} | {counts['fail']-nf} | {reward} | {t} | {report['peak_sample_bytes']/2**20:.1f} |")
s.append(f"| Harbor 0.28.0 oracle | 18 | 0 | 0 | 0 | 1.0 | {elapsed:.2f} | {verified['peak_sample_bytes']/2**20:.1f} |")
s.append(f'''
Both repetitions matched on every specimen score and mean. Native job `{native.name}` matched development exactly with zero exceptions. Slowest oracle verification was {max(times):.2f} s, giving {600/max(times):.2f}× against the 600 s timeout. The internal watchdog is 565 s. Timing does not affect scores within the watchdog.

The original blind suite was replayed with only the solver header digest and unprivileged UID adjusted for compatibility. Its acquisition, raw metrics, thresholds and seeds were preserved. On specimen 1 (121371), the new oracle produced the following original errors in axis order.

'''+', '.join(f'{x:.9g}' for x in get('original')[1][1])+'''.

## Control discrimination

The starter leaves the solver unimplemented. Standalone estimates compliance and Darcy permeability without the solver. Both fail the separate sweep. Static solves equilibrium but fits two optical channels with fixed filtration and pre-stretch. The reviewer control is byte-identical to b-controls/competent.py and b-controls/independent.cpp, including the independent QR solve, bounded robust inversion, four-frame trim, 101-frequency scan and joint harmonic refinement. Chirp additionally fits the shared quadratic phase. Response fit adds a two-resolution least-squares correction for geometry, filtration and midpoint pressure. The latter two isolate the need for field-aware transfer.

| Control | Geometry | Flux | Porosity | Pressure | Radial | Hoop | At least two violations |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for d in ['static','reviewer','fullclock','response']:
    vals=get(d)[1]
    assert len(vals)==12
    fails=[[x>y for x,y in zip(row,limits[1])] for row in vals]
    two=sum(sum(row)>=2 for row in fails)
    if d=='reviewer':
        strong=two
        assert strong>=4
    s.append('| '+controls[d]+' | '+' | '.join(map(str,map(sum,zip(*fails))))+f' | {two} |')
s.append('''
The last table counts individual ceiling violations. Raw check records, logs and times are in repair/<run>/. From this authoring directory, run repair/gate to reproduce the direct Docker trials and repair/native to launch a separate Harbor job. The original reviewer evidence remains in B-REPORT.md and b-controls/. The public SHA-256 inventory and anonymity audit are in PUBLIC-HANDOFF.md.
''')
assert max(times)<=120
(a/'A-REPORT.md').write_text('\n'.join(s))
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['moving-boundary arterial finite elements','anisotropic hyperelasticity with transverse pre-stretch coupling','porosity-dependent filtration and pressure closure','drifting-clock multi-sensor inversion','coarse-to-fine stress and transport calibration'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
