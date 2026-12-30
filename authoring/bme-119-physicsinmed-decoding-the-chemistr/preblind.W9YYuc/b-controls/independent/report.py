from pathlib import Path
import json,datetime
base=Path(__file__).resolve().parent
a=base.parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
data={}
timing={}
for agent in ['oracle','nop']:
    p=next((jobs/(task+'-'+agent)).glob('*/result.json'))
    trial=json.loads(p.read_text())
    assert trial['exception_info'] is None
    t=trial['verifier']
    timing[agent]=(datetime.datetime.fromisoformat(t['finished_at'])-datetime.datetime.fromisoformat(t['started_at'])).total_seconds()
    assert float((p.parent/'verifier/reward.txt').read_text())==0
    data['Harbor '+agent]=json.loads((p.parent/'verifier/results.json').read_text())
for x in ['nop','standalone-bypass','static','malformed','strong','enhanced']:
    data[x]=json.loads((base/x/'results.json').read_text())
    assert float((base/x/'reward.txt').read_text())==0
def metric(name,j):
    r=data[name]['cases']
    return r[-1]['rms'][j],max(c['rms'][j] for c in r[:-1])
cross=[list(map(float,row.split())) for row in (base/'cross.log').read_text().splitlines()]
assert len(cross)==12
obs,s,f,v=[max(row[i] for row in cross) for i in range(1,5)]
report=f"""# Blind verification of paired-cell dosimetry

**Needs Role A repair.** Harbor 0.28.0 produced reward 0.0 for both oracle and nop with zero exceptions. The oracle passed 11 records. Zero-based record 7 failed pulse and turnover, and pooled turnover also failed. The oracle met physical consistency on all 12 records. A separate replay found a −4.98% error on pulse index 20 in record 7. RMS normalized turnover errors by pathway were 0.0174978, 0.01520167 and 0.01307285. Investigate inference near the end of this train and reassess attainable accuracy under the specified noise before release.

## Independence and scope

The public files matched all handoff hashes. The scan found only standard license links and no identifying leaks. The arm64 physics-robotics base runs as root. The upstream water model retains 73 reaction channels, dose-rate-dependent production, chunking and dynamic peroxide, oxygen and acidity. The task is CPU-only. No contract ambiguity required a new grading rule.

The previous tests were set aside unopened in prior.34ZqmN. The independent tests and numeric fixtures were hashed in b-freeze.sha256 before opening the solution. Role A's earlier measurements refer to a different workload. No record was replaced after seeing oracle results.

Each family has two equally weighted records. Flash includes 1 µs exposures, depletion includes a zero-oxygen target, acid and alkaline reach pH 6.4 and 7.6, fractionated includes 0.6 s pulses and long dark intervals, and mixed spans several orders of magnitude in pulse duration. Seeds 119030–119041 set drift, modulated chirps, jitter, detector persistence, noise, dropouts and bursts. All trains deliver 30 Gy over 500 s. The hidden generator writes individual numeric NPY files. Regenerate by running physics.py in tests with an existing fixtures directory under the base image.

The grader uses a clean temporary input and output per process, validates fixed files and chunk ASTs, observes Python calls and module origins during the fixed driver, and checks input integrity. It samples process group RSS every 80 ms against 3 GiB. Sampling can miss short spikes and is not a security sandbox. Missing or malformed outputs, crashes, timeouts and nonfinite values fail closed. No malformed input outside the public record definition is required. Every record and the equal-weight pooled check are mandatory.

Independent LSODA replay with a BDF fallback integrates 15 states and three gross increments from each submitted dose train. A separate all-Radau regeneration across 12 cases found maximum observation differences of {obs:.5g} sigma and target state, flux and transformed speed differences of {s:.5g}, {f:.5g} and {v:.5g}. See b-controls/independent/cross.log.

## Native runs and controls

Harbor verifier time was {timing['oracle']:.6f} s for oracle and {timing['nop']:.6f} s for nop. The 600 s timeout allows {600/timing['oracle']:.2f}× oracle time. Trial artifacts are under synth/b-verify-jobs/{task}-oracle and the corresponding -nop job.

| Run | Passed | Failed | Failed families including pool | Reward |
|---|---:|---:|---|---:|
"""
for name,d in data.items():
    c=d['counts']
    fail=', '.join(k for k,v in d['families'].items() if v['fail'])
    report+=f"| {name} | {c['pass']} | {c['fail']} | {fail} | 0.0 |\n"
report+="""
Private controls are in b-controls/independent. Nop leaves the starter untouched. The compiled standalone bypass substitutes the driver. Malformed returns either NaN or a short vector. Static replays nominal doses with full chemical integration. Strong reruns the archived winning strategy unchanged with implicit sensitivity transport and robust iteratively reweighted inference including detector nuisance parameters. Enhanced adds a swept-frequency grid search, fitted quadratures and a jitter prior. Both use full target dynamics. The run.sh script takes the control name and uses the local b119-blind image built from environment.

## Accuracy

Headroom equals 100 × (limit − error) / limit. The required minimum is 15%.

| Axis | Scope | Oracle | Limit | Headroom | Archived strong | Enhanced |
|---|---|---:|---:|---:|---:|---:|
"""
defects=[]
for j,limits in zip(['pulse','peroxide','oxygen','acidity','turnover','rate'],[(.0078,.01),(.00048,.00081),(.00032,.00055),(.00052,.00092),(.007,.01),(.0056,.0079)]):
    for i,scope in enumerate(['pooled','worst']):
        x,y,z=[metric(name,j)[i] for name in ['Harbor oracle','strong','enhanced']]
        l=limits[i]
        h=100*(1-x/l)
        report+=f'| {j} | {scope} | {x:.11g} | {l} | {h:.3f}% | {y:.11g} | {z:.11g} |\n'
        if h<15: defects.append(f'{scope} {j} oracle {x:.11g}, limit {l}, headroom {h:.3f}% below 15%')
report+='\n| Physical consistency | Maximum | Limit | Headroom |\n|---|---:|---:|---:|\n'
for i,(j,l) in enumerate(zip(['state','gross increment','transformed speed'],[2e-6,2e-6,2e-4])):
    x=max(c['consistency'][i] for c in data['Harbor oracle']['cases'][:-1])
    report+=f'| {j} | {x:.10g} | {l} | {100*(1-x/l):.3f}% |\n'
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=task,defects=['Native oracle reward 0.0. Alkaline record 7 fails pulse and turnover. Pooled turnover also fails.',*defects]),indent=2)+'\n')
