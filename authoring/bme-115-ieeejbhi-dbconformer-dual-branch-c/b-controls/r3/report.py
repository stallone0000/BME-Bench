from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
data={}
print("""# Independent round 3 verification

The public handoff matched all ten digests. The only URL was the anonymous license. I found no identifying information. Docker inspected the neuro-signal ARM64 base with its default user unset and the task inherits root. The repository adaptation includes the chronological covariance update, temporal convolution, electrode encoder, both transformer branches, learned spatial pooling and calibrated classifier. This CPU task requires their live execution.

I archived the pre-existing tests unopened and recorded the independent suite in `b-freeze-current.sha256` before opening the solution. The tests require both starter edits, byte-identical frozen assets and the original covariance AST. Each worker gets one packet through a pipe and must commit before the next. The grader checks the covariance call and its arguments, layer types, calibrated state, all six module traces and all three returned tensors. The parent independently checks the field subspace and spectrum, gain bounds and carry, chronological whitening, clean and submitted graph replay and confident signs. A shared root container assumes the documented prohibition on grader tampering.

## Workload

Seeds are 837911 + 997i for zero-based subject i in table order. Reset windows rotate across 2, 3 and 4 after window 0. The ordinary sessions emphasize bridge strength, sustained faults, eight-sample outages, long delays, eight-contact losses, lateral rebound, dispersed base gains and dense bridges with transients. Three more amplify eye, muscle or both witnesses with stronger coupling. Combined adds dense bridging, longer outages, wider losses and frequent faults. Quiet contacts are selected for observability. Each axis weights six windows equally per subject and all 72 equally in the pool. Every check is mandatory.

The independent audit in `b-controls/r3/audit.py` checked all 72 windows including bridge balance, witness span after delay, gain recurrence, noise strata, spectrum and spatial support. Clean RMS was 3.90084709–4.09809114 µV, condition number 1.93653179–3.11749633 and unavailable fraction 0.18002930–0.21899414. The contract specifies valid packets only. The malformed control returns float32 fields.

## Controls

The private round 2 Role B controls were replayed unchanged. Strong uses bounded L-BFGS-B with analytic gradients, four robust stages, inverse variance weighting, spectral regularization and full electronics carry. Winner uses the archived three-stage optimizer. Static removes witnesses and projects with unit gain. Bypass substitutes an energy decoder. Failure at a prerequisite leaves dependent checks failed. RSS includes the shell, supervisor, judge and workers sampled every 50 ms, so shorter spikes can escape detection.

| Run | Reward | Pass | Fail | Total | Internal seconds | Peak bytes | Harbor exceptions | Harbor verifier seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for label,c in [('Oracle','oracle'),('Nop','nop'),('Bypass','standalone-bypass'),('Static','static'),('Strong','weighted'),('Winner','strong'),('Malformed','malformed')]:
    errors=sec='—'
    if c in ['oracle','nop']:
        job=jobs/(a.name+'-'+c)
        path=next(job.glob('*/verifier'))
        errors=json.loads((job/'result.json').read_text())['stats']['n_errored_trials']
        part=json.loads((path.parent/'result.json').read_text())['verifier']
        sec=(datetime.datetime.fromisoformat(part['finished_at'])-datetime.datetime.fromisoformat(part['started_at'])).total_seconds()
    else: path=b/c/'logs'
    r=data[c]=json.loads((path/'results.json').read_text())
    counts=r['counts']
    resource=r['families']['resources']
    print('|',label,'|',(path/'reward.txt').read_text().strip(),'|',counts['pass'],'|',counts['fail'],'|',counts['total'],'|',resource['seconds'],'|',resource['peak_bytes'],'|',errors,'|',sec,'|')
print("""
## Fidelity

Headroom is 100 × (1 − oracle / ceiling). Values below 15% miss the release target. A negative value also fails the contract.

| Subject | Axis | Ceiling | Oracle | Headroom % | Strong | Winner |
|---|---|---:|---:|---:|---:|---:|""")
for i,row in enumerate(data['oracle']['cases']):
    if 'value' not in row: continue
    v=row['value']
    print('|',row['family'],'|',row['check'],'|',row['limit'],'|',v,'|',round(100*(1-v/row['limit']),3) if v!=None else '—','|',*[str(data[c]['cases'][i]['value'])+' |' for c in ('weighted','strong')])
print("""
## Release blocker and reproduction

**Needs Role A repair.** The strong control passed all 77 checks, including all 51 confident windows. Its tightest constraint was pooled gain with 9.462% clearance. The oracle's tightest clearance was 22.885% on that same axis. The 600 s budget is 10.10 times the 59.42226 s Harbor verifier interval. Four times that interval is 237.68904 s. Oracle RSS had 43.16% clearance under 3 GiB.

The observed pooled gain would need a ceiling of at least 0.00616917247 to preserve 15% oracle clearance. That already admits the strong control at 0.00615660864728286. Tightening only that ceiling cannot solve this. On these subjects the dense transient field and erased scores and the combined field and erased scores show more separation. Validate changes across multiple independent draws before changing public limits. In particular, specify how quiet contacts and bank losses are selected relative to mode observability, and constrain the noise distribution within each stratum if discrimination depends on it. The frozen workload uses the best-conditioned of 60 random quiet subsets and splits lost banks equally between noise strata. Both are allowed by the public envelope. No tests or ceilings were changed after seeing these results.

Run from the benchmark root. The private directory named `weighted` is the strong control. The directory named `strong` is the byte-identical round 2 winner. The Harbor script replaces the two designated job directories.

```bash
id=bme-115-ieeejbhi-dbconformer-dual-branch-c
b=authoring/$id/b-controls/r3
sha256sum -c authoring/$id/b-freeze-current.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" weighted strong standalone-bypass static malformed
docker rmi -f bmebench-b-$id:verify
bash "$b/harbor.sh"
```
""")
