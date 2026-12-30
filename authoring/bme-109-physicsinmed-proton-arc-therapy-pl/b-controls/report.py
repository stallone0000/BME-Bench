import json
from pathlib import Path
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(f):
    return json.loads(f.read_text())
def trial(mode):
    root=next((jobs/(a.name+'-'+mode)).glob('*/verifier'))
    trial=read(root.parent/'result.json')
    assert trial['exception_info'] is None
    v=trial['verifier']
    dt=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    return read(root/'results.json'),float((root/'reward.txt').read_text()),dt
o,orr,ot=trial('oracle')
n,nr,nt=trial('nop')
m=read(b/'multistart/results.json')
assert m['counts']['pass']==12 and m['aggregate_pass']
axes=['Cold','Hot','Burden','Excess seconds']
lines=[]
add=lines.append
add(f"""# Independent grading report

**Needs Role A repair.** The oracle failed 10 cold-loss ceilings. A classical multistart planner passed all 12 phantoms and all four aggregate checks. The same frozen suite evaluated both. No limits were adjusted after solution access.

## Blind review and design

The six public hashes matched the handoff. Manual review found no identifying leaks or unresolved contract ambiguity. The authorized physics-robotics ARM64 base defaults to root. This is a CPU task. The original tests were moved unread into private storage. The independent suite was hashed in `b-controls/freeze.sha256` before opening the solution. A subsequent upstream comparison confirmed that the fixed planner retains ATOM's graph search and Ruckig transitions, with a renamed entry point, exception handling and cosmetic edits.

Each family contributes two cases and one sixth of each mean. Every case is mandatory. Seeds 715091–715102 vary windows, material points, phase offsets and pulse workloads. Rapid breathing stresses short phase bins. Dense interfaces add a moving steep depth gradient. Moving shadows increase tissue penalties. Slow gantry reduces acceleration. Pulse surges add periodic workload spikes. Wide arcs reach 216 angles, 192 points, 12 sectors and 40 choices per sector. Odd cases include complete obstruction regions. The smallest catalogue reset gap before trims is 10 mm.

The grader checks protected source bytes, imports the submitted source afresh per case and replays the result in a separate process using the independent copy of the fixed library. It checks slew, range resets, speed grid, exposure width, switch timing, optimality, strict depth bounds, midpoint phases and the worst point across all scenarios. The contract permits alternative optimization algorithms. The grader enforces integration and physically valid outputs without requiring the candidate to call a particular solver. Eleven private negative checks rejected malformed plans and invalid motion.

The shared container uses a 570 s internal deadline and samples process-session RSS every 40 ms against 3 GiB. Sampling can miss short spikes and count shared pages twice. Process separation provides fresh evaluation, with no security boundary against hostile root code. The verifier needs no network. The shell initializes failure logs and cleans temporary inputs on exit.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verify seconds | 600 s / verify |
|---|---:|---:|---:|---:|---:|---:|
| Oracle | {orr} | 2 | 10 | 0 | {ot:.6f} | {600/ot:.2f} |
| Nop | {nr} | 0 | 12 | 0 | {nt:.6f} | {600/nt:.2f} |

Peak sampled oracle RSS was {max(x['peak_bytes'] for x in o['cases'])/2**20:.2f} MiB. The timeout clears the fourfold requirement. The worst floor margin relative to its minimum was {min(x['minimum']/x['floor']-1 for x in o['cases']):.2%}.

## Private controls

| Control | Pass | Fail | Reward | Failed case IDs |
|---|---:|---:|---:|---|""")
for mode in ['nop','bypass','static','strong','multistart']:
    r=read(b/mode/'results.json')
    ids=[str(x['id']) for x in r['cases'] if not x['passed']]
    add(f"| {mode} | {12-len(ids)} | {len(ids)} | {(b/mode/'reward.txt').read_text().strip()} | {', '.join(ids) or 'None'} |")
add(f"""
Run `b-controls/run nop bypass static strong multistart` for the offline controls. Bypass replaces the upstream module. Static selects short low-MU windows and exact fastest speeds with zero trims. Strong caches Ruckig edges, solves speeds by dynamic programming, replays exact phases and optimizes normalized losses by sector mutation and block and single-layer coordinate descent. It failed hot loss on case 2 and cold, hot and time on case 7. Increasing only its trial count from 100 to 500 gave 20 restarts and a full pass in {sum(x['elapsed'] for x in m['cases']):.2f} summed case seconds. This fifth control invalidates the discrimination gate.

## Continuous checks

Margin equals one minus observed value divided by its ceiling. A negative margin is a failure.

| Axis | Oracle max ratio | Case margin | Oracle mean | Mean margin vs 0.97 | 500-trial max | 500-trial mean |
|---|---:|---:|---:|---:|---:|---:|""")
for j,axis in enumerate(axes):
    peak,base=[max(x['ratios'][j] for x in r['cases']) for r in [o,m]]
    mean=o['mean_ratios'][j]
    add(f"| {axis} | {peak:.9f} | {1-peak:.2%} | {mean:.9f} | {1-mean/.97:.2%} | {base:.9f} | {m['mean_ratios'][j]:.9f} |")
add("""
The following raw values use cold, hot, burden and excess seconds in order. Full precision is in the Harbor and control results.json files.

| ID | Family | Limits | Oracle | 500 trials |
|---:|---|---|---|---|""")
def fmt(v):
    return ', '.join(f'{z:.8g}' for z in v)
for x,y in zip(o['cases'],m['cases']):
    add(f"| {x['id']} | {x['family']} | {fmt(x['limits'])} | {fmt(x['losses'])} | {fmt(y['losses'])} |")
add("""
## Repair target

The reference search uses fixed weights of 1, 2, 2.2 and 0.032 and caps the floor penalty target at 2. It receives the limits but does not use them in ranking. Optimize with the supplied ceilings and full floor, then revalidate on fresh blind workloads. The 500-trial pass also warrants a harder discrimination check before release. Relaxing the cold limit alone would leave the classical pass intact.""")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
defects=[f"ORACLE_FAILED: Harbor oracle {orr}, 2/12 passed. Cold mean {o['mean_ratios'][0]} exceeds 0.97. Case 5 cold {o['cases'][5]['losses'][0]} exceeds 0.15. Fixed objective ignores case ceilings.",
f"COMPETENT_BASELINE_PASSED: 500-trial multistart scored 1.0 on 12/12. Means {m['mean_ratios']} vs 0.97 on each axis. See B-REPORT.md for per-case comparisons."]
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2)+'\n')
