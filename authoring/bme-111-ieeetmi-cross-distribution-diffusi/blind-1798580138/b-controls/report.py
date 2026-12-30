from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
lines=[]
add=lines.append
add("""# Role B independent verification

## Scope and independence

I read the permitted public files first, verified all 13 handoff digests and found no source citations, links, local identities or infrastructure paths in them. The imaging base is bmebench-base-imaging-gpu:arm64 and starts as UID 0. The task explicitly assigns CPU execution with zero GPUs. The CPU sampler runs the supplied FlowNet, classifier-free guidance and ICPlan after every update. The reconstruction uses paired fan-beam CSR matrices and a view-dependent detector. The contract permits custom solvers. Execution of the trusted prior and agreement with the physical operators are enforced outside the submission.

I archived the prior tests unread and wrote the complete verifier before opening the solution or private controls. The initial freeze and runs are in b-controls/initial. The initial oracle passed but worst projection RMSE 0.010235530145569 against 0.0119 left only 13.99% margin. After unblinding I raised the minimum image spread from 0.09 to 0.135 across the suite, keeping the same random draws, acquisitions and public scoring rules. The intermediate version is in b-controls/calibrated. I then made timeout cleanup ignore repeated termination signals. The final freeze is blind-freeze.sha256. All controls and both native jobs ran again after the last edit.

## Hidden design

Twelve equal-weight pairs use fixed seeds with staggered, jittered angular grids, N of 48 or 56, 38–40 views, 71 or 83 channels and radius from 1.5N to 4N. The phantoms contain heterogeneous tissue, low-attenuation cavities, a dense shell, a small inclusion and changing focal contrast. Each family contributes two scans to each arithmetic mean. All gates are mandatory.

| Family | Stress |
|---|---|
| Wrap | Angles beyond a revolution with varying radius |
| Channel excursions | Shared signed offsets reaching both limits |
| View loss | Locked full views and clustered missing bins |
| Impulses | Frequent signed outliers and higher heteroscedastic noise |
| Drift reversal | Alternating near-limit shifts with clipping |
| Focal change | Strong localized inter-section differences |

The generator asserts per-view and per-channel ordinary coverage and sensitivity using actual noise scales and impulse flags. Only the adapter inputs cross the pipe. Each acquisition case combines four stages of finite, shape, range, mask and lock validation, eight full-grid probes and six individual errors. Six additional cases test the pooled ceilings. One case tests execution and memory. After a fatal adapter error all unevaluated cases fail closed. A separate random inner-product audit over all scans had maximum absolute discrepancy 1.74e-12 or less.

The shell checks trusted digests and copies ordinary source files into a fresh directory. The worker runs as UID 65534 with an isolated interpreter, single-threaded math and no GPU. The parent scores the final prior output. The 3 GiB monitor samples summed container process RSS every 100 ms, which can double count shared pages or miss short peaks. The outer 585 s guard leaves time for cleanup. The timeout control injects SIGTERM into the timeout process during a deliberately stalled worker.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Verifier s | Trial s | Exceptions |
|---|---:|---:|---:|---:|---:|---:|""")
def elapsed(obj):
    return (datetime.fromisoformat(obj['finished_at'])-datetime.fromisoformat(obj['started_at'])).total_seconds()
for agent in ['oracle','nop']:
    job=jobs/(a.name+'-'+agent)
    trial=next(job.glob('*/result.json'))
    info=read(trial)
    stats=read(job/'result.json')['stats']
    v=trial.parent/'verifier'
    reward=float((v/'reward.txt').read_text())
    r=read(v/'results.json')
    ct=r['counts']
    sec=elapsed(info['verifier'])
    assert reward==float(agent=='oracle') and not stats['n_errored_trials'] and info['exception_info'] is None
    add(f"| {agent} | {reward} | {ct['pass']} | {ct['fail']} | {sec:.6f} | {elapsed(info):.6f} | 0 |")
    if agent=='oracle':
        oracle=r
        runtime=sec
        assert sec*4<=600
        assert r['cases'][:12]==read(next((b/'calibrated'/job.name).glob('*/verifier/results.json')))['cases'][:12]
peak=oracle['cases'][12]['peak_bytes']
probe=max(max(c['operators']) for c in oracle['cases'][:12])
add(f"""
The 600 s verifier allowance is {600/runtime:.2f} times oracle verification. Peak sampled RSS was {peak:,} bytes. Maximum operator error was {probe:.12g} against 1e-7. All twelve oracle metric and probe records matched the preceding native run exactly.

## Discrimination

| Control | Pass | Fail | Reward | Failed acquisition families |
|---|---:|---:|---:|---|""")
controls={}
for label in ['nop','standalone-bypass','static','strong','winner','malformed','timeout']:
    r=controls[label]=read(b/(label+'.json'))
    reward=float((b/(label+('.log' if label=='timeout' else '.reward'))).read_text().splitlines()[-1])
    assert reward==0
    ct=r['counts']
    fail=[k for k,g in r['families'].items() if g['fail'] and k not in ('pooled','execution')]
    if label in ('strong','winner'):
        assert len(fail)>=2 and r['cases'][12]['pass']
    add(f"| {label} | {ct['pass']} | {ct['fail']} | {reward} | {', '.join(fail) if ct['pass'] else 'worker stopped'} |")
add("""
Nop leaves the starter transpose shape incorrect. Standalone returns constant tissue and zero operators. Static solves for tissue with fixed encoder drift and zero offsets. Winner is the unmodified previously passing independent solver. It uses bounded L-BFGS-B, robust noise weighting, separable blur, joint calibration, spatial and section TV and prior feedback. Strong increases its iteration caps to 600/750/900/1100, increases section coupling and reduces final TV smoothing. Both optimizers completed all stages. Malformed emits a NaN. Timeout tests the signal path without waiting 585 seconds.

## RMSE and headroom

Margin is 100 times one minus the ratio of error to ceiling. Worst is the maximum over twelve scans for each method.

| Axis | Scope | Ceiling | Oracle | Strong | Winner | Oracle margin |
|---|---|---:|---:|---:|---:|---:|""")
for idx,c in enumerate(oracle['cases'][-6:]):
    key=c['name']
    for scope,limit in [('pooled',[.0022,.0023,.00082,.00061,.0185,.010][idx]),('worst',[.0027,.0029,.0011,.00083,.036,.0119][idx])]:
        def measure(r):
            if scope=='pooled': return r['cases'][13+idx]['value']
            return max(x['metrics'][key] for x in r['cases'][:12])
        x,y,z=map(measure,[oracle,controls['strong'],controls['winner']])
        margin=100*(1-x/limit)
        assert margin>=15
        add(f'| {key} | {scope} | {limit} | {x:.12g} | {y:.12g} | {z:.12g} | {margin:.2f}% |')
add("""
## Reproduction

From the repository root run the authoring directory's b-controls/native.sh with Bash for native jobs. Run b-controls/run.sh with arguments nop standalone-bypass static strong winner malformed and b-controls/interrupt.sh separately. The Docker control runner uses network isolation. Native records are under synth/b-verify-jobs with task ID suffixes -oracle and -nop. No internet access is needed. The public TOML does not explicitly set allow_internet. The grading code makes no network calls.
""")
(a/'B-REPORT.md').write_text('\n'.join(lines))
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=a.name,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=runtime,total_hidden_cases=19,wrong_controls_failed=5,independent_oracle_verified=True),indent=2)+'\n')
