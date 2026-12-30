from pathlib import Path
import json,datetime,math,shutil
b=Path(__file__).resolve().parent
a=b.parents[1]
root=a.parents[1]
task=a.name
out=[]
add=out.append
def read(d):
    return float((d/'reward.txt').read_text()),json.loads((d/'results.json').read_text())
def native(agent):
    j=root/'synth/b-verify-jobs'/f'{task}-{agent}'
    assert json.loads((j/'result.json').read_text())['stats']['n_errored_trials']==0
    p=next(j.glob('*/result.json'))
    t=json.loads(p.read_text())
    assert t['exception_info'] is None and t['reward_valid']
    dt=datetime.datetime.fromisoformat
    v=t['verifier']
    sec=(dt(v['finished_at'].replace('Z','+00:00'))-dt(v['started_at'].replace('Z','+00:00'))).total_seconds()
    d=p.parent/'verifier'
    for f in d.glob('*'):
        if f.is_file(): shutil.copyfile(f,b/(agent+'-'+f.name))
    reward,data=read(d)
    assert reward==t['verifier_result']['rewards']['reward']==float(agent=='oracle')
    return reward,data,sec
def metrics(data):
    return {(x['family'],x['name']):x for x in data['cases'] if 'limit' in x}
oracle,nop=map(native,['oracle','nop'])
m=metrics(oracle[1])
assert len(m)==78 and oracle[1]['counts']==dict(total=106,**{'pass':106},fail=0)
def margin(v):
    return (1-v['error']/v['limit'])*100
key=min(m,key=lambda k:margin(m[k]))
assert margin(m[key])>=15 and oracle[2]*4<=600
add(f"""# Round 2 independent verification

**Ready for Role C.** The oracle passed all 106 checks. Its smallest numerical margin was {margin(m[key]):.4f}% on {' '.join(key)}. The independent strong control failed 57 limits, with at least three failures in each regime. All four required controls scored zero.

## Blind review and execution

The nine public file hashes match the handoff. The public text and file names contain no identifying paper references, URLs, local account or host names, or private paths. The image inherits root from bmebench-base-neuro-signal:arm64. This CPU task uses no GPU or external data. The phantom extends the supplied functional connectivity code. After freezing the independent implementation, I compared the two locked expert forward methods to the local upstream Network/FC_SC_gen/models sources by Python AST. Both matched.

I moved the prior tests unopened to the private preblind directory before writing the new suite. The first implementation was frozen before opening solution files. A static run exposed a replay indexing error that counted a 25th scan. I separated the replay counter from its seed index and added partial result checkpoints for interrupted runs. Draws, metrics and ceilings stayed fixed. Both native jobs and the controls were rerun after the correction. The final manifest is b-controls/freeze.sha256. Earlier jobs are preserved outside the active job paths.

## Native Harbor 0.28.0

| Agent | Reward | Pass | Fail | Exceptions | Harbor verification seconds | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|""")
for agent,(reward,d,sec) in zip(['oracle','nop'],[oracle,nop]):
    c=d['counts']
    add(f"| {agent} | {reward} | {c['pass']} | {c['fail']} | 0 | {sec:.6f} | {d['cases'][-1]['peak_bytes']} |")
add(f"""
The 600 s outer timeout gives {600/oracle[2]:.2f}× the measured oracle verifier interval. The inner budget is 570 s. The monitor samples anonymous plus shared cgroup memory every 0.2 s with summed RSS fallback and fails above 3,221,225,472 bytes. The largest retained calibration discrepancy was {max(x['calibration'] for x in oracle[1]['cases'] if 'calibration' in x):.6g} against a strict 1e-10 limit.

## Workload and checks

Each row in tests/design has two independent streams keyed by 0x791cde35, 0x5aca1439 and zero-based scan number. All draws are kept. Each scan has one subject and 24 independent repeats under the same ordered recruitment pairs. The state recurrences continue across all boundaries. Repeated sources contribute separately. The first and last frame outages alternate, with two interior outages, sample drops and six network gaps. The twelve profiles cover ordinary acquisition, seven-frame loss, increased noise, frequent spikes, long transit, persistent spin history, strong partial volume, nine-frame loss with noise, high motion AR, gaps with impulses, strong event memory and combined stress.

The scoring process hashes the two locked modules before and after evaluation, calibrates raw echoes through the expert banks and passes only the masked signal and scan to a persistent worker. The worker calls the wrapper, tracks extraction, both correlations and module refinement, and checks input bytes and output schema. Only fixed-size float64 arrays return to the scorer. Saved predictions are ignored. This checks the documented path within Harbor's shared main container. It does not provide a security boundary against malicious root code.

Every scan checks finiteness, amplitude, response projection, nonconstant columns, temporal Pearson agreement, matrix range, symmetry, unit diagonals and lower-triangle eigenvalues. Scan zero must reproduce all four arrays exactly after the other 23 scans. The 106 checks comprise 24 scan gates, three integration checks, 78 limits and one resource check. Early failures report only checks reached. The contract defines valid scanner inputs only. Malformed outputs are tested with private controls. The independent audit reproduces calibration and six reductions on all 24 scans, tests zero error at truth and rejects eight invariant violations.

## Docker controls

The private Round 1 Role B implementations were reused unchanged for independent comparison. The standalone program writes an FC archive outside the wrapper. Static projects zero-filled measurements onto the basis. Strong searches nine delays, alternates robust weighted parcel fits and packet history estimation for twelve iterations, projects delay gradients, whitens event innovations and matches ordered covariance pairs. It propagates carry into cohort windows and shrinks subject FC. Its pooled cohort estimate passes. The other five pooled axes fail.

| Control | Reward | Pass | Fail | Total reached | Seconds | Peak bytes | Evidence |
|---|---:|---:|---:|---:|---:|---:|---|""")
controls={}
for name,label,detail in [
 ('nop','Nop','Legacy mask call'),
 ('standalone-bypass','Standalone bypass','Archive ignored, legacy mask call'),
 ('static','Static','Decoupled projection'),
 ('strong','Strong competent baseline','Alternating solver'),
 ('round1','Round 1 frozen oracle','Matches r1-freeze.sha256'),
 ('archived','Archived Round 0 winner','Verbatim recovered winner'),
 ('nonfinite','Nonfinite','NaN cohort'),
 ('mutation','Input mutation','Read-only signal'),
 ('replay','Stateful','Replay mismatch'),
 ('tamper','Scanner edit','Hash mismatch'),
 ('memory','Memory','Excess allocation')]:
    reward,d=read(b/name/'logs')
    assert reward==0 and d['cases'][-1]['family']=='Resources',name
    controls[name]=d
    c=d['counts']
    res=d['cases'][-1]
    if metrics(d):
        detail+=f", {sum(not v['passed'] for v in metrics(d).values())} missed limits"
    if any('timeout' in x['name'] for x in d['cases']):
        detail+=', timeout'
    add(f"| {label} | {reward} | {c['pass']} | {c['fail']} | {c['total']} | {res['seconds']:.3f} | {res['peak_bytes']} | {detail} |")
strong=metrics(controls['strong'])
old=metrics(controls['round1'])
assert sum(not v['passed'] for v in strong.values())==57 and len(old)==78
archive=[x['errors'] for x in controls['archived']['cases'] if 'errors' in x]
pair=[math.hypot(x,y)/math.sqrt(2) for x,y in zip(*archive[:2])]
add("""
The archive contains a Round 0 agent winner. Round 1 ended in repair, so the additional Round 1 check uses the exact frozen pre-repair oracle. The archived agent's first pair alone fails the following limits independently of runtime.

| R01 | Archived pair RMS | Ceiling |
|---|---:|---:|""")
for (k,v),x in zip(m.items(),pair):
    if x>v['limit']: add(f"| {k[1]} | {x:.10f} | {v['limit']:.5f} |")
add("""
## Numerical evidence

Margin is 100 × (1 − oracle RMS / ceiling). Comparisons use full precision. The pooled Change margin exceeds the preferred 24% upper target. Five other pooled margins are within the preferred range. Individual guards vary with the two fresh draws. No limits were retuned.

| Family | Axis | Oracle RMS | Strong RMS | Round 1 RMS | Ceiling | Margin % |
|---|---|---:|---:|---:|---:|---:|""")
for k in sorted(m,key=lambda k:k[0]!='Pooled'):
    v=m[k]
    add(f"| {k[0]} | {k[1]} | {v['error']:.10f} | {strong[k]['error']:.10f} | {old[k]['error']:.10f} | {v['limit']:.5f} | {margin(v):.4f} |")
add("""
## Reproduction

From the repository root, run the following commands. Native job records are under synth/b-verify-jobs. Private logs and scripts are under b-controls/r2. The scorer uses the frozen row and limit files for every run.

```bash
id=bme-117-npjdigitalme-braincsd-a-hierarchic
b=authoring/$id/b-controls/r2
sha256sum -c authoring/$id/b-controls/freeze.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" nop standalone-bypass static strong round1 archived nonfinite mutation replay tamper memory
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/control:ro" bmebench-b-$id:verify python3 /control/audit.py
bash "$b/native.sh" oracle nop
docker rmi -f bmebench-b-$id:verify || true
```
""")
(a/'B-REPORT.md').write_text('\n'.join(out))
status=dict(status='ready_for_c',task_id=task,harbor_oracle_reward=oracle[0],harbor_nop_reward=nop[0],oracle_verify_sec=oracle[2],total_hidden_cases=oracle[1]['counts']['total'],wrong_controls_failed=4,independent_oracle_verified=True)
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
