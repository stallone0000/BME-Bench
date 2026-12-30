from pathlib import Path
import json,datetime
root=Path.cwd().parent
task=root.name
jobs=root.parents[1]/'synth/b-verify-jobs'
def read(path): return json.loads(path.read_text())
def harbor(agent):
    job=jobs/(task+'-'+agent)
    trial=next(job.glob('*/result.json'))
    result=read(trial)
    assert result['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    v=result['verifier']
    delta=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    return trial.parent/'verifier',delta
oracle,ot=harbor('oracle')
nop,nt=harbor('nop')
def summary(folder):
    x=read(folder/'results.json')
    counts=x['counts']
    reward=float((folder/'reward.txt').read_text())
    return f"{counts['pass']} | {counts['fail']} | {reward} | {x['cases'][-1]['seconds']:.3f}"
controls=['nop','bypass','static','strong','independent-first','independent','malformed','offline-oracle']
out=f"""# Role B independent verification

**Disposition — needs_a_repair.** Standard bounded joint estimation passed every specimen and every average ceiling. The required discrimination gate failed. The result applies to this frozen suite. It does not establish performance on other draws permitted by the contract.

## Independence and public audit

All 28 handoff hashes matched. The public file and path scan found no identifying paper, repository or machine details. The authorized physics-robotics ARM64 base defaults to root. The public task retains the moving radial mesh, cached prestretches, nonlinear skeleton, strain-dependent filtration and coupled residual. No material scoring ambiguity was found. The manifest omits an explicit network restriction. The native Docker network was not internal. The private controls and separate oracle replay used Docker with networking disabled and a 3 GiB memory cap.

The prior tests were moved intact to pre-blind-tests without reading their contents. The new five-file suite was hashed in b-controls/frozen.sha256 before running Harbor or opening the solution. No hidden data or cutoffs were changed after that point.

## Method

Each of six equally weighted regimes contributes two of the twelve equally weighted specimens, one per coupling mode. Thick and thin walls test radial gradients and compliance. High prestretch tests stress recovery. Low fluid content tests permeability sensitivity. Compliant and stiff walls test both ends of the deformation response. Mesh sizes cover 16 through 24 even elements. Fixed seeds 71090–71101 drive acquisition reversals, clipped gauge noise, missing cells and two to four coherent corrupted frames. Optical bias and drift change sign across specimens. The chosen channel scales are 0.00012, 0.00021, 0.0018, 0.000021 and 0.000085. Validation spans 0.8 to 22 kPa with 2 kPa as the comparison load.

A separate library builds from the hashed public kernels without candidate code. SciPy solves the assembled system with pressure continuation. The grader checks every returned state independently for orientation, positive volume, interior porosity, flux sign, elemental pressure drops, residuals, endpoints, mid-wall fraction and solid area. It evaluates both stresses at both integration points. Each specimen must pass all six ceilings. Six separate mean checks, build integrity and the resource budget bring the total to 20 mandatory checks.

Only the submitted pair and checked sources enter the fresh build. Fit and validation use separate unprivileged processes and a rebuilt bridge. Invalid shapes, nonfinite values, range violations, crashes and deadline overruns fail closed. The 2600 MiB address-space limit is per process. Aggregate group RSS is sampled at 100 ms intervals, so very short peaks can escape detection. No GPU is requested.

## Harbor 0.28.0 shared main container

| Agent | Passed | Failed | Reward | Grader seconds | Harbor verification seconds | Exceptions |
|---|---|---|---|---|---|---|
| Oracle | {summary(oracle)} | {ot:.6f} | 0 |
| Nop | {summary(nop)} | {nt:.6f} | 0 |

The 600 s timeout is {600/ot:.2f} times oracle verification. The grader uses a 565 s budget. Native evidence is in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes. Harbor's host-side cost lookup fell back to cached data.

## Private controls

| Run | Passed | Failed | Reward | Grader seconds |
|---|---|---|---|---|
"""
for k in controls:
    out+=f"| {k} | {summary(Path(k))} |\n"
out+="""
The untouched starter and the standalone compliance and Darcy estimator cannot supply equilibrated states. Static uses the oracle forward solver with a fixed material. Strong uses that same solver to isolate an independent estimator. Independent-first had one failed process on thin specimen 2 and therefore no means. Independent initializes flow from current resistance and relaxes the scaled stopping tolerance from 0.08 to 0.9 times the requested tolerance while retaining the public certification limits. It replaces the forward solver as well, using finite differences, QR and backtracking. Both fits enumerate coupling modes, optimize all seven continuous material values, two drift terms and fifteen bounded load corrections, and refine least squares with a soft L1 loss. Neither discards suspect frames. Malformed returns eight NaNs. Reproduce from b-controls with `bash run.sh nop bypass static strong independent malformed offline-oracle`.

## Continuous errors

Margin is 100 times one minus oracle error divided by the ceiling. Individual rows show the maximum over specimens. Raw per-specimen numbers are in each results.json.

| Axis | Statistic | Oracle | Strong | Independent | Ceiling | Oracle margin |
|---|---|---|---|---|---|---|
"""
def stats(folder):
    rows=read(folder/'results.json')['cases']
    return [(r['name'],r['value'],max(s.get('errors',{}).get(r['name'],0) for s in rows),r['limit']) for r in rows if r['family']=='means']
details=[]
for o,s,b,cap in zip(stats(oracle),stats(Path('strong')),stats(Path('independent')),[.00275,.0145,.00495,.00434,.0095,.098]):
    for j,stat,limit in [(1,'mean',o[3]),(2,'maximum',cap)]:
        margin=100*(1-o[j]/limit)
        out+=f'| {o[0]} | {stat} | {o[j]} | {s[j]} | {b[j]} | {limit} | {margin:.2f}% |\n'
        details.append(f'{o[0]} {stat} {o[j]}/{s[j]}/{b[j]}/{limit}')
out+="""
## Repair request

The strongest conventional fit failed zero families. Oracle margins exceed the preferred 15–24% range. The contract gives no typical grading scales for the five channel noises beyond positivity. The chosen scales leave enough signal for component-wise robust fitting even with repeated offsets. Role A should specify representative noise and loading regimes and recalibrate their interaction with the published accuracy limits. Recheck both conventional fits on a new blind draw with at least 15% oracle margin. Specify offline networking in the manifest as well.
"""
(root/'B-REPORT.md').write_text(out)
(root/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=task,defects=['STRONG_BASELINE_PASSED: both matched and independent solvers received reward 1.0, 20/20 checks, 0 failed regimes. Oracle/strong/independent/ceiling for each statistic. '+', '.join(details),'OFFLINE_POLICY_UNSET: task.toml omits allow_internet = false or equivalent. Native Docker network was not internal.']),indent=2)+'\n')
