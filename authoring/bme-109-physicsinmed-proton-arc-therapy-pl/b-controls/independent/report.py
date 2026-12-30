from pathlib import Path
import json
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parent.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def vec(v): return ', '.join(f'{z:.8f}' for z in v)
report=['''# Independent proton arc verification

**Needs repair.** Both the 100-trial classical planner and the archived 500-trial strategy earn full credit. This finding applies to the independent workload and its ceilings. It does not establish a defect in the repaired reference planner. The independent limits leave too much room to distinguish search quality.

## Scope and reproducibility

All six public hashes matched. Inspection found no identifying leaks, ambiguous scoring rule or user override in the authorized ARM64 physics-robotics base. The base defaults to root. This CPU task retains the upstream ATOM search and Ruckig transfer clock. A whitespace-insensitive comparison confirmed the function rename, additional exception handling and comment edits. The integrated extension evaluates real transitions before optimizing the scenario-dependent range choices.

The public files alone supplied the motion, replay and scoring definitions. I archived the inherited tests unread before writing the suite. The first complete suite was hashed before opening the solution. A subsequent domain audit found two catalogues with an 8 mm gap, allowing equality under opposite 4 mm trims. I increased only the affected first ranges to enforce a minimum nominal gap of 9 mm. The original generator and hashes remain under `b-controls/independent/preflight`. No ceilings changed. The final suite was frozen again in `b-controls/independent/freeze.sha256` and all runs repeated.

Each of 12 mandatory families contributes 1/12 of each mean. Seeds are 409367 + 113i for zero-based i. Short and long breathing periods change phase sampling. Stiff and agile gantries vary acceleration and jerk. Tight aperture and pulse surges restrict reachable speeds. Distal shift increases scenario disagreement. Phase wrap approaches one cycle and includes fully obstructed samples and integer depths. Organ shadow and organ motion change crossing costs. Dense target reaches 192 points. Full catalogue reaches 216 angles, 12 sectors and 40 options per sector.

The verifier checks the protected prefix and imports the submitted module in a fresh process per case. A separate copy of the upstream code computes the optimum and replays the submitted path. This enforces the physical integration while permitting equivalent solvers. Each replay checks the output schema, ranges, slew, reset, velocity grid, switch times, exposure widths, minimum time, midpoint phase bins, strict depth band and minimum coverage across scenarios. Eleven private negative probes were rejected. See `b-controls/independent/check.log`.

The shell initializes failure logs and cleans temporary files. Offline Docker controls run with two CPUs and 3 GiB. The grader samples process group RSS every 40 ms and has a 585 s internal cutoff. Sampling can miss transients or double-count shared pages. Shared root execution cannot isolate malicious system changes. No GPU is required.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verify s | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|''']
data={}
for agent in ['oracle','nop']:
    job=jobs/(a.name+'-'+agent)
    p=next(job.glob('*/result.json'))
    doc=read(p)
    assert doc['exception_info'] is None and doc['reward_valid']
    ex=read(job/'result.json')['stats']['n_errored_trials']
    v=doc['verifier']
    dt=(datetime.fromisoformat(v['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(v['started_at'].replace('Z','+00:00'))).total_seconds()
    reward=float((p.parent/'verifier/reward.txt').read_text())
    res=read(p.parent/'verifier/results.json')
    c=res['counts']
    assert ex==0 and reward==float(agent=='oracle') and dt<=150
    report.append(f"| {agent} | {reward} | {c['pass']} | {c['fail']} | {ex} | {dt:.6f} | {600/dt:.2f}× |")
    if agent=='oracle': oracle=res
report.append('''
## Offline controls

The static planner chooses short low-MU windows and exact speeds with zero trims. The standalone replacement compiles but removes the protected library. The strong planner caches Ruckig edges, solves the speed lattice by dynamic programming, replays midpoint phases and optimizes the worst normalized loss with sector mutations, block shifts and single-layer coordinate descent. The archived variant uses 500 trials instead of 100. Scripts are in `b-controls`, with the current runner and raw outputs under `independent`.

| Run | Pass | Fail | Reward | Mean ratios in contract order |
|---|---:|---:|---:|---|''')
for m in ['nop','bypass','static','strong','multistart','previous_oracle','oracle']:
    r=data[m]=read(b/m/'results.json')
    c=r['counts']
    report.append(f"| {m} | {c['pass']} | {c['fail']} | {(b/m/'reward.txt').read_text().strip()} | {vec(r['means']) if r['means'] else 'unscored'} |")
assert all(x['loss']==y['loss'] for x,y in zip(oracle['cases'],data['oracle']['cases']))
report.append('''
## Headroom and discrimination

Harbor and offline oracle losses matched exactly. Margins equal one minus the observed ratio divided by its applicable cap. Per-case ratios must be at most 1 and means at most 0.97. The minimum coverage floor is 1. The timing equality and all validity checks are mandatory.

| Axis | Raw cap | Oracle max ratio | Case margin | Oracle mean | Mean margin | Strong max ratio | Archived max ratio |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for i,n in enumerate(['Cold','Hot','Burden','Excess seconds']):
    def mx(r): return max(x['ratios'][i] for x in r['cases'])
    u=mx(oracle)
    v=oracle['means'][i]
    report.append(f"| {n} | {oracle['cases'][0]['limits'][i]} | {u:.8f} | {1-u:.2%} | {v:.8f} | {1-v/.97:.2%} | {mx(data['strong']):.8f} | {mx(data['multistart']):.8f} |")
report.append(f"""
Minimum oracle coverage was {min(x['minimum'] for x in oracle['cases']):.8f}. Maximum sampled RSS was {max(x['peak_bytes'] for x in oracle['cases'])/2**20:.2f} MiB.

Raw losses below follow cold, hot, burden, excess seconds. All rows have ceilings 0.67, 0.67, 1.3, 80. Full precision appears in the JSON logs.

| Family | Oracle | Strong | Archived 500 |
|---|---|---|---|""")
for x,y,z in zip(oracle['cases'],data['strong']['cases'],data['multistart']['cases']):
    report.append(f"| {x['family']} | {vec(x['loss'])} | {vec(y['loss'])} | {vec(z['loss'])} |")
report.append('\nFor the next blind run, calibrate case-specific ceilings with an independent feasible planner before freezing. Require both classical controls to fail on multiple regimes while retaining the required oracle margins.')
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
defects=[]
for m in ['strong','multistart','previous_oracle']:
    assert data[m]['counts']['pass']==12
    defects.append(f"{m} scored 1.0 (12/12). Mean ratios {data[m]['means']} vs oracle {oracle['means']} and mean cap 0.97. All case losses met [0.67, 0.67, 1.3, 80.0]. See B-REPORT.md.")
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
