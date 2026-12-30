from check import *
import os,re
os.chdir(Path(__file__).resolve().parent)
a=Path('..')
def frozen(name):
    return json.loads(Path('frozen-'+name+'/verifier/results.json').read_text())
def log(path):
    return (path/'run.log').read_text()
def row(*x): print('|',' | '.join(map(str,x)),'|')
def table(*x):
    row(*x)
    row(*['---']*len(x))
def pct(x): return f'{x:.2f}%'
def detail(x,c): return f'{x:.7f} ({pct(100*(1-x/c))})'
r=frozen('oracle11')
q=frozen('oracle12')
for key in ('counts','cases','families'): assert r[key]==q[key]
assert r['counts']['pass']==96
b=frozen('oracle-before')
name='respiratory_step'
print((a/'report-head').read_text().replace('Each suite has','Each crowded development suite has').replace('The grader creates','The development grader creates'))
print('''## Repair and frozen replay

The original development suite remains under unread.7lfWE1/tests. Role B independently built the current task verifier with five targets per scan, 480 per suite. Both suites exercise the same interface and public limits. The frozen verifier passes only scan inputs to the inference subprocess, reads JSON predictions and keeps annotations in the parent. All four frozen test hashes and nine public hashes are unchanged.

The zero-shift initialization treated genuine synchronous displacement as evidence against the very tracks needed to measure it. The first projected least-squares solve now uses every eligible track at unit weight. Two subsequent solves reweight residuals against estimated motion. A weaker ridge limits shrinkage of genuine steps where few tracks overlap. The final center adds shared motion back to a confidence-weighted oblique fit. A 0.15% width reduction balances missed and excess area. The line fit uses both section confidence and a robust residual weight, and final corner clipping uses the full two-pixel bound. The axial profile receives more weight in the width estimate and the late robust HU scale is less aggressive on noisy edges. Association, coordinate limits and the data generator remain fixed.
''')
for label,v in [('Before',b),('After',r)]:
    c=v['families'][name]['values']['center']
    print(f"{label} repair the frozen suite passed {v['counts']['pass']}/96. Respiratory center error was {c:.12f} mm ({pct(100*(1-c/.192))} reserve).\n")
table('make(7,k)','Before sum, mm','After sum, mm','Common before','Common after')
for k in range(8):
    (x,n),(y,m)=[v['cases'][56+k]['observations'][2] for v in (b,r)]
    row(k,f'{x:.9f}',f'{y:.9f}',int(n),int(m))
print('''
## Accuracy

Percentages give 100 × (1 − loss / ceiling) using each conditional area ceiling with the observed opposing loss. Worst rows take the smallest reserve per column across 12 regimes. Miss and false positive rates use the number of truth identities as denominator. All structural checks passed with zero violations. The independent frozen suite has substantial spare capacity. The first two additional seeds (fresh and holdout) informed calibration after their initial runs. The separate validation suite also exposed a narrow margin, leading to stronger rejection of overlapping enhancement in the local fit. The final independent sample was run after initial calibration. It motivated confidence weighting of the oblique fit to reduce center errors at lateral contacts. Its first run exposed an invalid output volume. The finalizer now intersects its corrected corners with the documented field bounds, maintaining the correction limit because the incoming boxes are already in bounds. All stress seeds are retained and reported. The large reserves on isolated metrics are reported without clipping. The crowded suites are the binding calibration workloads. No thresholds were changed to compensate for the different scene densities.
''')
headers=['Missed area','Excess area','Center mm','Diameter mm','Change mm','Miss','FP']
table('Frozen',*headers)
for family,f in r['families'].items():
    row(family,*[detail(v,f['limits'][k]) for k,v in f['values'].items()])
print()
table('Crowded',*headers)
for s in ['dev','fresh','holdout','validation','finalcheck']:
    data=metrics(Path(s+'-oracle11'))
    assert len(data)==13 and all(d[-1]=='PASS' for d in data)
    _,v,p,(fn,fp,n),_=data[-1]
    row(s,*[f'{x:.7f} ({pct(h)})' for x,h in zip(v,p)],*[detail(x/n,.05) for x in (fn,fp)])
    row(s+' worst',*[pct(min(d[2][i] for d in data[:-1])) for i in range(5)],*[pct(100*(1-max(d[3][i]/d[3][2] for d in data[:-1])/.05)) for i in range(2)])
print()
table('Suite','Seed','Seconds','Peak MiB','600 s ratio','Repeat check')
for s,seed in zip(['frozen','dev','fresh','holdout','validation','finalcheck'],[735192,831509,826405317,193064821,74051221,295083641]):
    logs=[log(Path(s+'-oracle'+str(i))) for i in [11,12]]
    times=[]
    for l in logs:
        assert 'reward=1.0' in l
        m,sec=re.search(r'real\s+(\d+)m([.\d]+)s',l).groups()
        times.append(60*int(m)+float(sec))
    peak=max(int(re.search('peak=(\\d+)',l)[1]) for l in logs)/2**20
    trace='identical case observations and family scores'
    if s!='frozen':
        t=[re.search('trace (\\w+)',l)[1] for l in logs]
        assert t[0]==t[1]
        trace=t[0]
    row(s,seed,', '.join(map(str,times)),round(peak,2),f'{600/max(times):.2f}×',trace)
print()
table('Control','Frozen reward','Frozen failed regimes','Development reward','Development failed regimes')
for c in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','taper']:
    v=frozen(c)
    fail=[k for k,x in v['families'].items() if k!='pooled' and not x['passed']]
    assert v['counts']['pass']==0
    d=metrics(Path('dev-'+c)) if c!='taper' else []
    row(c,0,len(fail) if len(fail)==12 else ', '.join(fail),0 if d else '—',', '.join(x[0] for x in d[:-1] if x[-1]=='FAIL') if d else '—')
print("""
The radial-profile control fails all five pooled continuous axes on the crowded suite. Seven regimes fail at least two continuous axes. Counting single-axis failures gives nine. On the frozen suite it merges consecutive targets, failing both conditional area limits and the miss cap in axial_neighbors, plus pooled missed area. The additional taper control reproduces Role B’s robust ellipse fit and Hungarian assignment with width-based early termination. It fails pooled missed area and five frozen regimes. The simpler independent baseline without early termination also scored zero in B-REPORT.md.

## Reproduction

Run ./dev build from the authoring directory. Use ./repair/run frozen oracle 11 and repeat with 12. Substitute dev, fresh, holdout, validation or finalcheck for the other suites. Replace oracle with a control directory name and omit the run index to reproduce controls. Run ./repair/native for a new Harbor job. The regression in a-controls/motion_regression.py checks a separate noiseless reverse step with staggered tracks. The single public smoke remains interface-only. Run python3 audit.py to refresh the public manifest and remove the temporary development image after verification.
""")
native=max(Path('.').glob('repair-*/*/verifier/results.json'),key=lambda p:p.stat().st_mtime)
v=json.loads(native.read_text())
res=json.loads((native.parent.parent/'result.json').read_text())
assert res['exception_info'] is None and res['verifier_result']['rewards']['reward']==1.
assert v['cases']==r['cases'] and v['families']==r['families']
from datetime import datetime
secs=(datetime.fromisoformat(res["verifier"]["finished_at"])-datetime.fromisoformat(res["verifier"]["started_at"])).total_seconds()
assert secs<120
print(f"Native Harbor oracle returned 1.0 with 96/96, no exception and identical case observations. Verification took {secs:.3f} seconds. Inference took {v['inference_sec']:.3f} seconds at peak RSS {v['peak_kib']} KiB. Evidence in repair/{native}.")
print("""
## Final checks

The minimum observed continuous reserve across the six workloads was 15.08% on finalcheck regime 04 center distance. The held-out samples are independent of the development seed. Their initial failures were used during repair, so the repeat checks measure determinism and regression coverage. They do not establish a statistical lower bound for other samples. The finalcheck pooled margins span 18.54%–23.91%. The only crowded pooled reserve above 24% is missed area on holdout (27.16%). No grade limits were relaxed. The stricter development workload remains private to respect the frozen replay.

The reverse-step regression had less than 0.028 mm maximum center displacement. Both field-edge checks and the interface smoke passed. See repair/regression.log and repair/solution.sha256. The protected files and test hashes were verified independently of the solution digests.
""")
for s in ['dev','fresh','holdout','validation','finalcheck']:
    for _,_,reserve,counts,status in metrics(Path(s+'-oracle11')):
        assert min(reserve)>=15 and max(counts[:2]) <= .05*counts[2] and status=='PASS'
for f in r['families'].values():
    assert all(value<=.85*f['limits'][key] for key,value in f['values'].items())
