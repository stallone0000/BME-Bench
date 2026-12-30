import json,datetime
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):return json.loads(p.read_text())
def duration(data):
    start,end=[datetime.datetime.fromisoformat(data[k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
    return (end-start).total_seconds()
runs={}
print("""# Independent verification · round 0

**Needs Role A repair.** The oracle passes the public gates. Its worst volume error leaves 9.20628% of the limit unused. The release gate requires at least 15% for each continuous limit. Keep the independent workloads fixed while improving the solver.

## Public surface and independence

All eight public files matched PUBLIC-HANDOFF.md. No paper, personal author, venue, identifier, repository link, private path, host, username or mirror was found. The mandatory MIT organizational attribution remains visible. The authorized imaging base inherits root. The public instructions and zero GPU reservation specify CPU. No GPU dependency or malformed image inputs were imposed. The public contract specifies ties, domain, directions, aggregation and hard gates.

I moved the pre-existing tests unread into b-controls/preexisting-tests, wrote the replacement suite and saved b-controls/frozen.sha256 before opening the solution. Post-freeze review confirmed SpatialTransformer and VecInt in the upstream TransMorph model. The verifier exercises the imported modules directly, including self-composition of both signs of the estimated physical velocity. It checks behavior numerically and does not require source text identity.

## Design and checks

Six equally weighted regimes each have two pairs. Cases 0 and 6 emphasize rotation, 1 and 7 anisotropic sampling, 2 and 8 reversed tissue contrast, 3 and 9 differential receive bias, 4 and 10 phase ghosts with elevated noise, and 5 and 11 focal change. Shared material coordinates define two independently sampled scans with moving bilateral structures, sulci, ventricles and texture. Each direction contributes half of each case score. The pool weights cases equally. The operator check, each pair and the pool are mandatory.

The parent computes interpolation and both weighted derivatives from corner weights, integrates via SciPy and evaluates all eleven determinant stencils across both full interiors. It checks 512 stratified landmarks per direction, boundary tails, transported labels, log-volume, corrected cycle residual and physical second derivatives. The private audit.py independently compares determinants against direct matrices, rejects collapsed, reflected and locally folded fields, checks half ties and bounds and verifies zero errors for all 24 true fields.

Each fresh worker receives only the current input, uses a distinct unprivileged UID, isolated Python and a temporary working directory. Candidate results are shape, dtype, finiteness and length checked. The first pair runs twice for deterministic output. Submitted prediction files have no role. The worker group is killed on timeout. Memory observations sample cgroup anonymous memory plus shared memory every 50 ms. Brief peaks between samples may escape observation. Manual runs additionally use a hard 3 GiB cap with no swap. The public Harbor container specifies 4096 MiB.

## Native Harbor 0.28.0

| Agent | Reward | Verify s | Trial s | Exceptions | Sampled bytes |
|---|---:|---:|---:|---:|---:|""")
for name in ('oracle','nop'):
    job=jobs/(a.name+'-'+name)
    trial=next(job.glob('*/result.json'))
    t=read(trial)
    path=trial.parent/'verifier'
    runs[name]=read(path/'results.json')
    reward=float((path/'reward.txt').read_text())
    errors=read(job/'result.json')['stats']['n_errored_trials']
    assert t['exception_info'] is None and errors==0 and reward==float(name=='oracle')
    sec=duration(t['verifier'])
    if name=='oracle':oracle_sec=sec
    print(f"| {name} | {reward} | {sec:.6f} | {duration(t):.6f} | {errors} | {runs[name]['peak_bytes']} |")
print(f"""
The 600 s verifier budget is {600/oracle_sec:.3f}× the oracle verifier duration. Native evidence is under synth/b-verify-jobs/{a.name}-{{oracle,nop}} in each trial's verifier directory.

## Discrimination

| Implementation | Pass | Fail | Total | Reward | Failed MRI families | Failed pooled metrics |
|---|---:|---:|---:|---:|---:|---|""")
for name in ('standalone-bypass','static','strong-competent-baseline','strong-smoothed'):
    runs[name]=read(b/name/'results.json')
    assert float((b/name/'reward.txt').read_text())==0
for name,d in runs.items():
    c=d['counts']
    n=sum(v['fail']>0 for k,v in d['families'].items() if k not in ('operators','pool'))
    print(f"| {name} | {c['pass']} | {c['fail']} | {c['total']} | {float(not c['fail'])} | {n} | {', '.join(d['cases'][-1]['failed']) or 'none'} |")
print("""
The standalone script executes a centroid predictor and saves a prediction without repairing either imported class. The static control repairs the spatial operator and estimates only physical centroid translation. The strong control uses local normalization, a support channel, centroid initialization and three scales of symmetric midpoint Demons with Gaussian fluid and elastic regularization over 62 iterations. The additional smoothed variant applies a 7.5 mm Gaussian to the velocity before integration. Round 0 has no prior winner.

## Quantitative comparison

Worst values are independent maxima across bidirectional case means. Headroom is 100 × (ceiling − oracle) / ceiling. Raw unrounded values are preserved in results.json for every run.

| Metric | Gate | Oracle | Strong | Smoothed | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|---:|""")
for metric,limits in zip(('landmark','surface','overlap','volume','cycle','bending'),[(1.4,1.74),(2.61,3.24),(.125,.15),(.5,.596),(.0225,.0277),(.86,.93)]):
    for mode,limit in zip(('pool','worst'),limits):
        def value(name):
            rows=runs[name]['cases']
            return rows[-1]['errors'][metric] if mode=='pool' else max(r['errors'][metric] for r in rows[1:-1])
        o,h,g=map(value,('oracle','strong-competent-baseline','strong-smoothed'))
        print(f'| {metric} | {mode} | {o:.12f} | {h:.12f} | {g:.12f} | {limit} | {100*(1-o/limit):.5f}% |')
print("""
## Counterexample and replay

Run the native Harbor oracle and nop commands in the task request from the benchmark root with proxies unset. Use the unchanged tests verified by running sha256sum -c against b-controls/frozen.sha256 from the task tests directory. Select cases with id 8 in verifier/results.json. The second contrast pair uses anatomy.pair(8), seed 353266, shape (42,50,46), spacing (160/42,198/50,168/46) mm. The oracle directional volume errors are 0.5328354912997076 and 0.5494256553574837. Their mean is 0.5411305733285956. A 15% margin at 0.596 requires at most 0.5066, a reduction of 0.0345305733285956. The minimum tested determinant is 0.804294427220738. This is a volume accuracy issue despite preserved orientation.

Reproduce manual controls from the authoring directory with `bash b-controls/run.sh standalone-bypass static strong-competent-baseline strong-smoothed`. The native nop is the untouched control. Remove the manual image after replay. Recheck all twelve case means and pool limits after any solver change, particularly the pose case with the second highest volume error.
""")
print('| Case 8 metric | Oracle | Strong | Smoothed | Ceiling |')
print('|---|---:|---:|---:|---:|')
for key,limit in zip(('landmark','surface','overlap','volume','cycle','bending'),(1.74,3.24,.15,.596,.0277,.93)):
    print('|',key,'|',*(str(runs[name]['cases'][9]['errors'][key])+' |' for name in ('oracle','strong-competent-baseline','strong-smoothed')),limit,'|')
