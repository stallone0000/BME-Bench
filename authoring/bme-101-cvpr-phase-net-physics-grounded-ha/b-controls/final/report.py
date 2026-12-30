from pathlib import Path
from datetime import datetime
import json
base=Path(__file__).resolve().parent
a=base.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p): return json.loads(p.read_text())
def trial(n):
    p=next((jobs/(a.name+'-'+n)).glob('*/result.json'))
    d=read(p)
    assert d['exception_info'] is None
    v=d['verifier']
    duration=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
    reward=float((p.parent/'verifier/reward.txt').read_text())
    assert reward==d['verifier_result']['rewards']['reward']
    return read(p.parent/'verifier/results.json'),duration,reward
o,t,r=trial('oracle')
n,u,s=trial('nop')
assert r==1 and s==0 and t*4<=600
controls=['nop','standalone-bypass','static','strong-competent-baseline','short-window','chirp','nan','badshape','cap']
data={i:read(base/i/'logs/verifier/results.json') for i in controls}
pairs=list(zip(o['cases'][:-1],data['chirp']['cases'][:-1]))
assert len(pairs)==65 and all(x['value']<=.85*x['limit'] and y['passed'] for x,y in pairs)
binding=max(pairs,key=lambda p:p[1]['value']/p[1]['limit'])
x,y=binding
def detail(x,y):
    return f"{x['family']} {x['name']} {x['value']} / {y['value']} / {x['limit']}"
defect=f"COMPETENT_BASELINE_PASSES. The independent recursive calibration and three-harmonic local chirp solver in b-controls/chirp earned 1.0 (66/66). Oracle / baseline / ceiling for the tightest baseline comparison and pooled scores are " + ', '.join(detail(x,y) for x,y in [binding]+pairs[-5:])+'.'
lines=[f"""# Independent verification decision

**Needs Role A repair.** {defect}

The calibrated optical fields and short outages let a conventional local quadratic phase fit track the changing rate. The baseline uses online two-coefficient recursive least squares, global sinusoidal correction, capped spatial reweighting, fixed-point inversion of the gate and three Gauss–Newton steps per observation. It accesses only the two public streams. Keep this control in the next calibration round. Test sustained losses and faster clock variation against both implementations before setting new operating points. The result applies to this fixed suite.

## Blind design and integrity

All eight public hashes matched. The public files contained no identified provenance or host leaks. The authorized neuro-signal arm64 image retains root. Existing tests were moved unopened to b-original-tests. The initial freeze preceded solution access. A JSON serialization failure in the first run required converting a NumPy comparison to a Python bool. The two manifests in b-controls record that change. All reported results use the corrected verifier with unchanged recordings and scoring.

The parent checks the workspace firmware digest and executes its private copy on every recording. The upstream spatial softmax and gated residual match the supplied source at lines 207–228 and 275–295 with the benchmark's fixed parameters and causal padding. Each unprivileged worker receives one observation per reply through binary pipes. Spatial outputs are collected before causal batched readout. Each temporal worker call sees only one feature vector. The CPU harness samples combined process memory every 150 ms using PSS with RSS fallback. Sampling can miss brief peaks. The shell reserves time for timeout cleanup and starts with a failing result. This is process separation, not a complete sandbox against malicious Python.

## Native Harbor 0.28.0

| Agent | Reward | Exceptions | Verify seconds | Peak KiB | Passed | Failed |
|---|---:|---:|---:|---:|---:|---:|
| oracle | {r} | 0 | {t:.6f} | {o['peak_kib']} | 66 | 0 |
| nop | {s} | 0 | {u:.6f} | {n['peak_kib']} | 0 | 1 |

The 600 s budget is {600/t:.2f} times the oracle duration. Unrounded oracle margins range from {min(100*(1-x['value']/x['limit']) for x,y in pairs):.3f}% to {max(100*(1-x['value']/x['limit']) for x,y in pairs):.3f}%. The tightest falls within the preferred 15–24% band.

## Offline control matrix

Each Docker run used two CPUs, 3 GiB, disabled networking and fresh source copies. The archived short-window modules match the Role A archive byte for byte. The strong fixed-frequency solver uses spectral acquisition and weighted harmonic regression. Early interface rejection records only the attempted gate. R01–R12 count separately from the pooled checks.

| Control | Passed | Failed | Failed regimes | Reward |
|---|---:|---:|---:|---:|"""]
for i,d in data.items():
    c=d['counts']
    f=sum(v['fail']>0 for k,v in d['families'].items() if k.startswith('R'))
    reward=float((base/i/'logs/verifier/reward.txt').read_text())
    lines.append(f"| {i} | {c['pass']} | {c['fail']} | {f if c['total']==66 else 'unscored'} | {reward} |")
lines.append("""
## Workloads and margins

Each row has two analytic and two driven-tissue recordings with independent random streams seeded by [938271, row index, recording index] using zero-based indices. The 40,320 exposures include moving light patterns, glints, exposure drift, variable visibility, three noisy sites and four disjoint outages per recording. Rank is checked by Cholesky after removing common frame intercepts. Each recording also passes the seven-site feasibility bound. The weighted regional RMS uses latent interference at target time. The remaining errors use the six-frame delay and include the transition from target 119. All means pool individual eligible samples. One failed comparison vetoes reward.

| Regime | Nominal Hz | Excursion Hz | Missing sites | Outage frames | Field scale | Noise scale |
|---|---:|---:|---:|---:|---:|---:|""")
import ast
tree=ast.parse((base/'chirp/tests/camera.py').read_text())
rows=ast.literal_eval(next(z.value for z in tree.body if isinstance(z,ast.Assign) and z.targets[0].id=='rows'))
for i,(f,d,m,g,l,v) in enumerate(rows,1):
    lines.append(f'| R{i:02} | {f} | {d} | {m} | {g-2}–{g+1} | {l} | {v} |')
lines.append("""
Margins equal 100 × (1 − oracle / ceiling). Raw JSON in the Harbor trial directories and b-controls/final retains full precision.

| Family | Axis | Oracle | Chirp | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|""")
for x,y in pairs:
    lines.append(f"| {x['family']} | {x['name']} | {x['value']:.9f} | {y['value']:.9f} | {x['limit']:.3f} | {100*(1-x['value']/x['limit']):.2f}% |")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',defects=[defect]),indent=2)+'\n')
