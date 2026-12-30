from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
assert len((b/'timing_probe.log').read_text().splitlines()) == 8
lines=['''# Independent proton arc verification

**Ready for C.** Both native Harbor baselines behaved as required. All seven private controls scored zero.

## Scope and independence

The public review found no provenance or infrastructure identifiers. The authorized ARM64 physics-robotics base defaults to root. The current task configuration disables runtime networking. Before this repair the handoff matched five public files and had a stale hash for task.toml. The updated handoff covers all six files.

The original blind build kept the calibrated phantoms and limits together, replaced invocation, replay, aggregation and shell code, and extracted the protected prefix from the starter. The suite was frozen before solution inspection. The manifest and prior files are in b-controls/r3-blind. The original comparison to upstream ATOM.py confirmed the motion code with a renamed search function, additional Ruckig exception handling and comment and formatting changes.

## Role C timing repair

The public contract now specifies the 575 s shared launch and running-process checks, the 585 s Python grader timeout, and the outer 600 s Harbor limit. All five verifier files match the blind freeze manifest. No physics, workloads, scoring thresholds or timeouts changed.

The private timing_probe.py runs the real grading loop with a simulated monotonic clock and child process. After a preceding replay, launch and running checks at 574.999 s passed with final replay ending at 579 s. Launches at 575 and 575.001 s failed. Running checks at 575 and 576 s failed. A simulated timeout command exercised the actual shell wrapper, preserving success at 584.999 s and writing failure results at 585 and 585.001 s. The probe checks the wrapper arguments and fallback, without waiting for a real timeout. See timing_probe.log.

## Verification design

Each fresh Python process loads the actual workspace source and calls plan once. The parent checks the prefix, regenerates the phantom and runs its own ATOM search and Ruckig transfers. It verifies native integer lists, size, window membership, trim bounds and slew, range order and reset, grid endpoints, aperture, switch minima and minimum time. The submitted clock determines the midpoint phase. Strict depth hits contribute obstruction-weighted coverage and squared burden across all three scenarios. The minimum coverage floor and all four ratios are mandatory. Each phantom has weight 1/12 in each pooled ratio. The case ceilings are 1 and the pooled ceilings are 0.94.

The grader ignores workspace outputs and uses a temporary reply stream, process-group cleanup, a shared deadline and failure logs. CPU-only controls ran offline with two CPUs and a 3 GiB cgroup. Harbor uses the shared main container. The 50 ms process-group RSS samples can miss brief peaks or double-count shared pages. Root access limits protection against hostile system changes. The contract permits alternate search implementations. Integration is enforced at the extension and physical replay boundaries.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Verify seconds | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|''']
for agent,expected in [('oracle',1),('nop',0)]:
    job=jobs/(task+'-'+agent)
    trial=next(job.glob('*/result.json'))
    info=read(trial)
    assert info['exception_info'] is None and info['reward_valid']
    assert read(job/'result.json')['stats']['n_errored_trials']==0
    v=info['verifier']
    sec=(datetime.fromisoformat(v['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(v['started_at'].replace('Z','+00:00'))).total_seconds()
    path=trial.parent/'verifier'
    r=read(path/'results.json')
    reward=float((path/'reward.txt').read_text())
    assert reward==expected and r['counts']['pass']==12*expected
    lines.append(f"| {agent} | {reward} | {r['counts']['pass']} | {r['counts']['fail']} | 0 | {sec:.6f} | {600/sec:.2f}× |")
    if expected:
        oracle=r
        elapsed=sec
        assert 4*sec<=600
rows=oracle['cases']
for ref in ['oracle1','oracle2']:
    earlier=read(a/'round3'/ref/'results.json')
    for x,y in zip(rows,earlier['cases']):
        assert x['ratios']==y['ratios'] and x['losses']==y['loss'] and x['minimum']==y['minimum'] and x['delivery']==y['seconds']
lines.append(f"""
The oracle matched both archived calibration runs exactly on losses, ratios, minimum coverage and delivery times. Its lowest coverage was {min(x['minimum'] for x in rows):.6f} against 1. Peak sampled candidate RSS was {max(x['peak_bytes'] for x in rows)/2**20:.2f} MiB. Headroom is one minus the observed ratio divided by the relevant ceiling.

| Axis | Worst ratio | Case headroom | Mean ratio | Pooled headroom |
|---|---:|---:|---:|---:|""")
for i,axis in enumerate(['Cold','Hot','Burden','Excess seconds']):
    worst=max(x['ratios'][i] for x in rows)
    mean=oracle['mean_ratios'][i]
    assert worst<=.85 and mean<=.94*.85
    lines.append(f'| {axis} | {worst:.8f} | {1-worst:.3%} | {mean:.8f} | {1-mean/.94:.3%} |')
lines.append("""
## Discrimination

The standalone control compiles a replacement module without the motion library. Static uses exact speeds for short low-MU windows and leaves trims at zero. Strong uses cached Ruckig transitions, dynamic programming, exact moving anatomy, worst-ratio optimization, block shifts and coordinate descent over 100 trials. Multistart repeats the archived winning 500-trial search. The compiled baseline uses eight starts, sector swaps, phase-aware warm starts and trim polishing. The previous oracle uses fixed-weight annealing. All five integrated planners completed physical replay on every case.

| Control | Pass | Fail | Reward | Mean cold | Hot | Burden | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|""")
controls={}
for name in ['nop','bypass','static','strong','multistart','strong_competent_baseline','previous_oracle']:
    p=b/'runs'/name
    result=read(p/'results.json')
    assert float((p/'reward.txt').read_text())==0 and result['counts']['total']==12
    controls[name]=result['cases']
    c=result['counts']
    m=result['mean_ratios']
    if name not in ['nop','bypass']: assert m and c['fail']>=2
    values=' | '.join(f'{x:.6f}' for x in m) if m else '— | — | — | —'
    lines.append(f"| {name} | {c['pass']} | {c['fail']} | 0.0 | {values} |")
lines.append("""
## Mandatory regimes

Seeds follow 409367 + 113i in the order below, starting at zero. The suite varies breathing period and excursion, acceleration and jerk, exposure aperture, monitor-unit surges, distal displacement and organ motion. Phase wrap uses the predecessor of 1, exact integer depths and fully obstructed samples. Dense target reaches 192 points. Full catalogue reaches 12 sectors, 216 angles and 40 choices per sector.

| Regime | Oracle cold | Hot | Burden | Seconds | Compiled baseline violations | Previous oracle violations |
|---|---:|---:|---:|---:|---|---|""")
for i,x in enumerate(rows):
    values=' | '.join(f'{z:.6f}' for z in x['ratios'])
    errors=[' + '.join(controls[n][i]['errors']) or 'pass' for n in ['strong_competent_baseline','previous_oracle']]
    lines.append(f"| {x['family']} | {values} | {errors[0]} | {errors[1]} |")
lines.append("""
## Evidence

Private scripts and outputs are in b-controls/r3-blind. The run script takes a control name. The harbor.sh script runs the native pair from the repository root and replaces those two job directories under synth/b-verify-jobs. The probe log records 12 catalogue and mechanical checks, 13 rejected malformed or physically invalid plans, strict band endpoints, partial and total obstruction, and three aggregation probes including pooled-only failure. The freeze manifest verifies the final test files from the repository root.""")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=elapsed,total_hidden_cases=12,wrong_controls_failed=len(controls),independent_oracle_verified=True),indent=2)+'\n')
