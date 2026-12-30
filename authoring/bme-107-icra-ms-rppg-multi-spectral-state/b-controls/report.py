from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
jobs=Path('synth/b-verify-jobs')
def read(p):
    return json.loads(p.read_text())
def measures(c):
    return {k['name']:k for k in c['cases'] if 'limit' in k}
def trial(agent):
    d=jobs/(task+'-'+agent)
    p,=d.glob('*/result.json')
    data=read(p)
    assert data['exception_info'] is None and data['reward_valid']
    v=data['verifier']
    elapsed=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    log=p.parent/'verifier'
    reward=float((log/'reward.txt').read_text())
    assert reward==float(agent=='oracle')
    return read(log/'results.json'),elapsed,reward
o,sec,_=trial('oracle')
nop,nsec,_=trial('nop')
A=measures(o)
B=measures(read(b/'strong-competent-baseline/logs/verifier/results.json'))
assert len(A)==len(B)==78 and all(i['pass'] for i in B.values())
def comparison(k):
    return f"{k} oracle {A[k]['value']}, baseline {B[k]['value']}, ceiling {A[k]['limit']}"
defect='Strong competent baseline scored 1.0 (117/117), failing zero axes and zero regimes on the independent suite. '+'. '.join(comparison(k) for k in A if k.startswith('pooled/') or k=='fast_flow/increment')+'.'
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[defect]),indent=2)+'\n')
with (a/'B-REPORT.md').open('w') as f:
    def line(s=''):
        print(s,file=f)
    line(f"""# Independent grading report for {task}

**Needs Role A repair.** The classical estimator passed all 78 numerical limits, all 36 clip checks, integration, replay and memory. Only three of four negative controls were rejected. The closest pass was pooled rate at {B['pooled/rate']['value']} bpm against 0.37 bpm. The closest regime limit was fast-flow increment at {B['fast_flow/increment']['value']} against 0.155.

Recalibrate difficulty using independent held-out scans and the classical control below. In particular, evaluate harder time-varying rate and shutter schedules with reduced regional observability. Document the intended operating range and test for separation on two or more axes while retaining oracle margin. The current result establishes a discrimination failure on these draws. It makes no claim about performance on other draws.

## Blind review and integration

The original ten public hashes matched. I found no identifying provenance in the public surface or substantive contract ambiguity. The Dockerfile inherits root from bmebench-base-neuro-signal:arm64. I set the missing allow_internet flag to false and updated its public handoff hash. The final native pair ran with that policy. Previous files were moved intact to previous.xeM5Gk before replacement. The seven files in b-freeze.sha256 were frozen before solution inspection. No scoring limits or workloads changed after that point.

A persistent unprivileged worker receives fresh sample arrays. AST comparison permits changes only within the two requested bodies. The parent checks calibration and scan integrity, imports trusted source copies and executes both RGB and NIR through differential normalization, convolution, fusion and sequence scans for H(P) and H(Q). The worker receives H(P) to estimate rate. The contract permits using P alone. A shuffled replay checks determinism. Invalid shape, dtype, nonfinite values, physical bounds, input mutation, instrument state changes, crashes and timeouts fail closed. The suite checks malformed outputs. The contract defines no required behavior on malformed sensor dictionaries.

The memory monitor samples summed resident memory for the grader and worker session about every 120 ms. Shared pages can be counted twice and shorter peaks can escape observation. No GPU is assigned. The 570 s internal watchdog leaves Harbor time for cleanup.

## Workloads

Each family uses three independent deterministic draws with seed components 382401, family index and replicate index. All include log-density exposure integration, unequal fixed transit delays, three harmonics, respiratory gain, cardiac-band illumination, Gaussian noise, coherent highlights and sparse corruptions. Family indices follow this order.

| Family | Stress |
|---|---|
| wander | Smooth sinusoidal rate drift plus a ramp |
| acceleration | Alternating 6 bpm/s ramps |
| red_dropout | Prolonged red loss and a shorter NIR outage |
| infrared_rescue | 45 frames with no visible channels |
| glare | Four coherent 5 by 5 specular patches |
| stagger | Wider, asynchronously drifting shutters |
| occlusion | Missing whole frames and partial spatial masks |
| fast_flow | Common rate near 155 bpm |
| slow_flow | Common rate near 65 bpm |
| heterogeneous | Spatially varying noise with a 16-fold multiplier range |
| interference | Strong near-fundamental illumination fluctuations |
| combined | Broad shutters, missing data, glare and occlusion |

## Native Harbor 0.28.0

| Agent | Reward | Passed | Failed | Verify seconds | Exceptions | Peak sampled KiB |
|---|---:|---:|---:|---:|---:|---:|""")
    for name,c,d,r in [('oracle',o,sec,1.),('nop',nop,nsec,0.)]:
        line(f"| {name} | {r} | {c['counts']['pass']} | {c['counts']['fail']} | {d:.6f} | 0 | {c['cases'][-1]['peak_rss_kib']} |")
    line(f"""
The 600 s limit provides {600/sec:.2f} times the oracle verification duration. Native logs are under synth/b-verify-jobs/{task}-oracle and the corresponding -nop job.

## Private controls

Run bash authoring/{task}/b-controls/run followed by the control name from the repository root. Counts cover executed checks. An invalid submission stops at its first fatal error.

| Control | Pass | Fail | Total | Reward | Result |
|---|---:|---:|---:|---:|---|""")
    for name,reason in [('nop','Zero pulse variance'),('standalone-bypass','Replacement reader rejected by AST check'),('naive','Regional green medians and static rate fail every numerical limit'),('strong-competent-baseline','All regimes and pooled axes pass')]:
        log=b/name/'logs/verifier'
        c=read(log/'results.json')['counts']
        line(f"| {name} | {c['pass']} | {c['fail']} | {c['total']} | {(log/'reward.txt').read_text().strip()} | {reason} |")
    line("""
The classical control uses seven Huber reweighting steps to regress regional signals and illumination separately per camera. It fuses the shutter equations using marginal inverse variances and a third-difference penalty. A local linear chirp fit profiles three harmonic quadratures per region, then interpolates rate with a cubic spline. No ground truth, seeds or case identifiers enter that estimator. No numbered previous round was supplied.

## All numerical limits

Headroom equals 100 times one minus oracle error divided by the ceiling. The smallest margin exceeds 15% and is well above the preferred 15–24% range. Values below use the stored float representations.

| Check | Oracle | Classical | Ceiling | Oracle headroom |
|---|---:|---:|---:|---:|""")
    for k in sorted(A,key=lambda k:not k.startswith('pooled/')):
        v=A[k]['value']
        limit=A[k]['limit']
        line(f"| {k} | {v} | {B[k]['value']} | {limit} | {100*(1-v/limit):.2f}% |")
