from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
jobs=a.parents[1]/'synth/b-verify-jobs'
lines=['# Round 2 independent verification','',
'The public SHA-256 values matched the handoff. Public files contain no identified provenance or private infrastructure strings. The authorized ARM64 imaging base defaults to root. The contract and zero GPU reservation require CPU execution. This task exercises actual depth backprojection, dual softmax matching, weighted Procrustes and deformation pyramid operators in a causal mesh registration pipeline.',
'',
'The independent verifier was frozen before solution inspection. See `b-controls/r2-freeze.sha256`. The previous tests were moved to private storage without reading them. No manual image build was needed.',
'',
'## Workloads and enforcement','',
'Run `views.sequence(j)` with j from 0 through 17. The seed is 385021 + j. Consecutive groups of three vary roll, spike density with descriptor decoys, exposure bias, shutter motion, relaxation under high load and tool coverage. Each anatomy has seven epochs. The generator validates observability, probe conditioning, visible support, noise bounds and reference barriers. It hides the response bed after epoch two.',
'',
'The worker receives one acquisition at a time. The parent withholds future frames until it has replayed the current reply. It reconstructs both stages and history with pristine fixed code, checks signed endpoint and swept tetrahedral volumes, depth, edge ratios, normals and rendering, then computes six errors. The unprivileged worker runs from a clean root-owned copy and checks both calls and input integrity. The parent samples cgroup memory and enforces the deadline. These checks do not constitute a hardened sandbox against arbitrary malicious Python.',
'',
'Each patient, regime and pool counts as one mandatory case with six simultaneous limits. An early abort fails pending cases. The contract gives each epoch equal weight within its aggregate and requires binary reward.',
'','## Native Harbor 0.28.0','',
'| Agent | Reward | Verify seconds | Exceptions | Peak sampled bytes |','|---|---:|---:|---:|---:|']
for name in ['oracle','nop']:
 p=next((jobs/(a.name+'-'+name)).glob('*/result.json'))
 d=json.loads(p.read_text())
 v=d['verifier']
 sec=(datetime.fromisoformat(v['finished_at'])-datetime.fromisoformat(v['started_at'])).total_seconds()
 r=float((p.parent/'verifier/reward.txt').read_text())
 assert d['exception_info'] is None and d['verifier_result']['rewards']['reward']==r
 data=(p.parent/'verifier/results.json').read_text()
 (b/(name+'.json')).write_text(data)
 lines.append(f"| {name} | {r} | {sec:.6f} | 0 | {json.loads(data)['peak_bytes']} |")
lines+=['','The 600 s verification timeout is 8.88 times the oracle duration. The worker budget is 480 s. The sampled memory ceiling is 3,221,225,472 bytes.',
'','## Discrimination','',
'| Submission | Pass | Fail | Reward | Failed regimes |','|---|---:|---:|---:|---:|']
data={}
for name in ['oracle','nop','bypass','static','r1_winner','strong_competent_baseline','harmonic','nan','mutate','support']:
 d=data[name]=json.loads((b/(name+'.json')).read_text())
 c=d['counts']
 lines.append(f"| {name} | {c['pass']} | {c['fail']} | {float(c['fail']==0)} | {sum(not f['passed'] for f in d['families'].values())} |")
lines+=['','The standalone rigid estimator replaces engine.py. The static fit uses iteratively reweighted similarity matching with zero commands. The archived winner matches the seven hashes in r2/controls.sha256. The supplied competent baseline jointly optimizes both exposures, calibration, motion, descriptors and causal mechanics. The additional harmonic variant augments that solver with six linear sine and cosine nuisance coefficients and ridge regularization. It uses no hidden labels or fitted answer files. Additional probes submit NaN weights, change V and nominate only eleven vertices.',
'','## Numerical comparison','',
'Each group shows the maximum of the corresponding means. Headroom is 100 × (ceiling − oracle) / ceiling. Strain is in percent, other errors in mm. The JSON files retain full precision.',
'','| Scope | Metric | Ceiling | Oracle | Headroom | Strong | Harmonic | Round 1 |','|---|---|---:|---:|---:|---:|---:|---:|']
for label,sl in [('Pool',slice(-1,None)),('Regime',slice(18,24)),('Patient',slice(18))]:
 for i,metric in enumerate(data['oracle']['metrics']):
    cap=data['oracle']['cases'][sl][0]['limits'][i]
    def worst(name):
        return max((c['values'][i] for c in data[name]['cases'][sl] if 'values' in c), default=float('nan')) if 'frames' in data[name] else float('nan')
    o=worst('oracle')
    lines.append(f"| {label} | {metric} | {cap} | {o:.10f} | {100*(1-o/cap):.3f}% | {worst('strong_competent_baseline'):.10f} | {worst('harmonic'):.10f} | {worst('r1_winner'):.10f} |")
lines+=['','## Reproduction','',f'From the benchmark root run `bash authoring/{a.name}/b-controls/round2/run.sh harmonic strong_competent_baseline r1_winner static bypass nan mutate support`. Each replay uses the frozen tests, fresh public workspace and disposable offline ARM64 container. Native jobs are under `synth/b-verify-jobs/{a.name}-{{oracle,nop}}`.']
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
with (a/'B-REPORT.md').open('a') as out:
 print("""
## Decision

**needs_a_repair**. The clean harmonic control scores 1.0 on all 25 cases, including all six regimes. The measurement model gives the spatial frequency, so each residual coordinate is exactly a linear combination of two known fields. An ordinary ridge fit can estimate those six weights alongside the motion parameters. This control does not enforce the fixed amplitude or use the oracle's phase constraint. It discards the nuisance weights when submitting the 22 commands. Compare `harmonic/fit.py` with `strong_competent_baseline/fit.py` under the replay directory.

The oracle and this baseline have nearly identical errors. For example, the baseline even has lower pooled calibrated lift error. Reducing the pooled material ceiling enough to reject 0.088978 mm would leave less than 2% slack for the oracle. Avoid fixing this by tightening thresholds alone. Recalibrate with the harmonic control, including independent seeds. Consider making partial-view inference depend on additional observed information across epochs that an unconstrained per-frame linear fit cannot recover. Document identifiability guarantees and verify that any revised task retains at least 15% oracle margin.
""",file=out)
 winner=data['r1_winner']
 if 'failure' in winner:
    print('Round 1 failed all 17 completed patients before the 480 s timeout. Its first patient had material error 5.1679341778 mm against 0.116 mm. It terminated with',winner['failure'],'. Missing aggregates are marked nan. Completed patient cases are preserved in r1_winner.json.',file=out)
 prior=json.loads((b/'prior-harmonic.json').read_text())
 print('A separate post-freeze replay against the pre-existing verifier gave',prior['counts']['pass'],'passes and',prior['counts']['fail'],'failures. Run `bash authoring/'+a.name+'/b-controls/round2/prior.sh harmonic` to reproduce. This auxiliary check does not enter the frozen score.',file=out)
