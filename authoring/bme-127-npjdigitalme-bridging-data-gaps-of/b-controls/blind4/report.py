from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parents[1]
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def load(path):
    return json.loads(path.read_text())
data={}
times={}
trials={}
for agent,reward in [('oracle',1.),('nop',0.)]:
    job=jobs/(task+'-'+agent)
    trial,=job.glob('*/result.json')
    trials[agent]=trial.parent.name
    j=load(trial)
    assert load(job/'result.json')['stats']['n_errored_trials']==0 and j['exception_info'] is None
    assert j['reward_valid'] and float((trial.parent/'verifier/reward.txt').read_text())==reward
    times[agent]=(datetime.datetime.fromisoformat(j['verifier']['finished_at'].replace('Z','+00:00'))-datetime.datetime.fromisoformat(j['verifier']['started_at'].replace('Z','+00:00'))).total_seconds()
    data[agent]=load(trial.parent/'verifier/results.json')
for key in ['bypass','static','strong','archive']:
    data[key]=load(b/key/'results.json')
    assert float((b/key/'reward.txt').read_text())==0.
for key in ('oracle','strong'):
    assert load(b/'first'/(key+'.json'))['cases']==data[key]['cases']
assert times['oracle']<=150
cross=[line.split() for line in (b/'cross.log').read_text().splitlines()]
assert len(cross)==12
lines=[]
for key,x in data.items():
    c=x['counts']
    assert c['pass']==(12 if key=='oracle' else 0)
    failed=sum(f['fail']>0 for f in x['families'].values())
    lines.append(f"| {key} | {int(x['accepted'])}.0 | {c['pass']} | {c['fail']} | {failed} | {x['elapsed']:.3f} | {x['peak_bytes']/2**20:.2f} |")
metrics=[]
for agg,limits in [('RMS',[.107,.18725,.107,.14445]),('Maximum',[.128,.224,.128,.1728])]:
    for j,name in enumerate(['Forecast','Mortality','Calibration','Domain']):
        def value(k):
            r=data[k]
            return r['pooled'][j] if agg=='RMS' else max(c['scores'][j] for c in r['cases'])
        margin=100*(1-value('oracle')/limits[j])
        assert margin>=15
        metrics.append(f"| {name} {agg} | {value('oracle'):.10f} | {value('strong'):.10f} | {value('archive'):.10f} | {limits[j]} | {margin:.3f}% |")
report=f"""# Independent four-epoch replay verification

**Ready for C.** Both Harbor 0.28.0 Docker jobs completed with zero exceptions on ARM64. The native oracle earned 1.0 and the untouched starter earned 0.0. The four required controls and the archived round-zero winner all failed.

## Public audit and independence

The 19 public hashes matched PUBLIC-HANDOFF.md. Inspection found no paper identifiers, personal or host identifiers, private paths or mirror links. The license contains generic Creative Commons references. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. The task runs an actual recurrent ICU encoder, next-hour decoder, conditional discriminator and sampler extension. The synthetic exercise measures update fidelity and makes no claim about clinical efficacy.

I moved the superseded tests aside unread. I froze all six new verifier files before opening the solution. See b-controls/blind4/blind-freeze.sha256 and the initial audit.py and watch.py there. The final freeze.sha256 includes an import namespace fix, stricter signature checking and explicit family totals and weights. Cohorts, reference implementation and numerical gates are unchanged. The native oracle and strong baseline reproduced every case score exactly after those changes.

## Hidden suite

Each family has two independently generated cohorts and weight 1/6. Even cases use 14 sources and odd cases 16. The generator shuffles admissions after assigning source and outcome. Every source has 36–48 stays. The admission, checkpoint and ranking seeds are 875341+i, 98231+i and 45912+i. The ranking audit uses exact signed squared cosine comparisons with ties, near ties, negative similarities, extreme powers of two and widths 2, 8 and 32.

| IDs | Regime | Perturbation |
|---|---|---|
| 0–1 | Shock | Transient tachycardia and falling arterial pressure |
| 2–3 | Hypoxia | Progressive desaturation and faster respiration |
| 4–5 | Renal | Rising creatinine across the first day |
| 6–7 | Fever | Oscillating temperature and heart rate |
| 8–9 | Drift | Opposing sensor trends across channels |
| 10–11 | Gaps | Carried observations and late creatinine center fill |

The worker computes all references before importing the submission. It calls the supplied recurrent model on individual prefixes, differentiates the losses at intermediate tensors and advances a separate full-bank checkpoint with alternating Adam steps. Sampling variances use the exposed rows within each outcome stratum. Momentum and accumulated error are carried over all four epochs. Each cohort must pass all four individual limits and the suite must also pass all four equally weighted pooled RMS limits.

The supervisor verifies protected file digests, stages Python source in a fresh temporary tree, ignores saved outputs and monitors process-group RSS every 100 ms with a 3 GiB limit and 565 s deadline. Tests enforce direct bases, signatures, input and checkpoint integrity, response tolerance, finite arrays, support, weight bounds and outcome mass. Unspecified malformed inputs carry no extra obligations. The shared Python interpreter checks integration but cannot prove the internal algorithm or isolate malicious interpreter modifications. No custom system-call restrictions are installed.

## Controls and native results

| Run | Reward | Pass | Fail | Failed families | Worker s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

The starter raises NotImplementedError. The standalone encoder lacks the required recurrent base and fails before scoring. Static replay chooses the closest standardized response rows to each stratum centroid with equal weights. The strong control adapts the independent round-one B implementation with exact ranking and current limits. It recomputes all checkpoints, uses the full momentum quadratic, runs eight starts with fourteen support sweeps each and line-minimizes feasible pairwise transfers. Archive runs the saved round-zero winner unchanged. All three numerical controls passed the interface and conservation checks.

| Axis | Oracle | Strong | Archive | Ceiling | Oracle reserve |
|---|---:|---:|---:|---:|---:|
{chr(10).join(metrics)}

Reserve is 100 × (1 − observed/ceiling). The frozen draw gives more than the preferred 24% reserve. I kept the independently drawn cohorts. Case 0 alone gives strong-control errors {', '.join(f'{x:.9f}' for x in data['strong']['cases'][0]['scores'])} in table order. A separate comparison against the oracle trajectory found maximum absolute disagreement {max(float(r[2]) for r in cross):.3g} across 192 matrices. Epoch-zero error consumed at most {max(float(r[3]) for r in cross):.3g} of the allowed tolerance.

Harbor trial {trials['oracle']} took {times['oracle']:.6f} s in verification. The 600 s timeout gives {600/times['oracle']:.2f}× coverage. Trial {trials['nop']} took {times['nop']:.6f} s. Native receipts are in synth/b-verify-jobs/{task}-oracle and the matching -nop directory.

## Reproduction

From the benchmark root run the following. The Harbor script replaces the two named verification jobs.

```bash
id={task}
b=authoring/$id/b-controls/blind4
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" strong archive static bypass
bash "$b/cross.sh"
bash "$b/harbor.sh"
docker rmi -f bmebench-b-$id:verify
python3 "$b/report.py"
```
"""
(a/'B-REPORT.md').write_text(report)
(a/'B-STATUS.json').write_text(json.dumps(dict(status='ready_for_c',task_id=task,harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=times['oracle'],total_hidden_cases=12,wrong_controls_failed=4,independent_oracle_verified=True),indent=2)+'\n')
