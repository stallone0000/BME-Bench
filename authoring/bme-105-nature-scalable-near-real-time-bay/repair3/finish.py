from pathlib import Path
import json
d=Path(__file__).resolve().parent
a=d.parent
tags='oracle1 oracle2 nop standalone_bypass decoupled_or_static deep1024 strong_competent_baseline'.split()
def read(t,n): return (d/t/n).read_text().strip()
cases={}
report="""# Role A repair · weighted progressive display

## Execution

The immutable C++ driver constructs dated cell trees and both demographic models. The editable traversal marks full-tree MRCAs and carries recurrent marker switches through visible subtrees. The installed event sweep integrates exposure between events and propagates joint probabilities. The serial coalescent density counts all branches even when a marker is missing. The ratio of densities changes the target distribution of histories. A separate Python event sweep checks each draw, then scores the submitted panel using independent reference values.

Every prefix keeps the prior loaded IDs. Display weights can change with cache size, subject to positive floors and caps. One vector must simultaneously represent the lineage, marker, dispersion, temporal change and covariance features (L, M, D, T, C). The reference constructs centered inner products, explores replacements with bounded mass transfers, refines each prefix and compares six complete loading paths. It uses one fixed scale vector and seed across all inputs. There are no case lookups. The existing 12 regimes are unchanged.

The original deep solver reproduced its 13/13 pass under the previous ceilings with uniform display weights. The final deep1024 replay uses the same three C++ files from B. The strong control uses the new public limits, 1,024 randomized greedy starts, exact single exchanges across all prefixes and five axes, then box-constrained quadratic reweighting on every candidate prefix before ranking complete panels. Static selects the highest corrected weights after accurate reconstruction. The standalone Python solver computes its own curves and panel on the smoke input and leaves the linked modules untouched.

## Docker evidence

ARM64 image 4d7883ddbd1578a7843f5ebdae6bf5eeb0a79dbe35e283a4c89b77d4470c1c26. Fresh network-disabled CPU containers with two CPUs, 3 GiB memory and swap total, automatic removal. Both starter and oracle passed make smoke. Reproduce after building the specified dev tag with repair3/run followed by the run names below. Logs, cgroup peaks and verifier JSON reside under repair3/<run>.

|Run|Reward|Passed / 13|Failed regimes|Regimes failing ≥2 axes|Elapsed s|Peak MiB|
|---|---:|---:|---:|---:|---:|---:|
"""
def fail(r):return ''.join(c for c,x,y in zip('LMDTC',r['axes'],r['limits']) if x>y)
for t in tags:
 reward=read(t,'reward.txt')
 data=json.loads(read(t,'results.json'))
 rows=cases[t]=data['cases']
 assert len(rows)==13 and all('errors' in r for r in rows[:-1]),t
 assert reward==('1.0' if t.startswith('oracle') else '0.0')
 sec,peak=map(int,read(t,'resources').split())
 assert peak<=3*2**30 and sec<=120
 multi=sum(len(fail(r))>=2 for r in rows[:-1])
 report+=f"|{t}|{reward}|{data['counts']['pass']}|{sum(not r['pass'] for r in rows[:-1])}|{multi}|{sec}|{peak/2**20:.2f}|\n"
assert multi>=4
oracle=cases['oracle1']
assert [{k:v for k,v in r.items() if k!='seconds'} for r in oracle]==[{k:v for k,v in r.items() if k!='seconds'} for r in cases['oracle2']]
slow=max(int(read(t,'resources').split()[0]) for t in tags[:2])+1
report+=f"""
All numerical results and decisions matched across two consecutive oracle runs. Allowing one second for timer granularity gives at least {600/slow:.1f}× timeout margin. The slowest single oracle case took {max(r['seconds'] for t in tags[:2] for r in cases[t][:-1]):.3f} s of 30 s.

## Quantitative locks

Each cell gives the maximum oracle penalty in the stated scope, its ceiling and percent headroom (100 × (1 − value / ceiling)). The pooled row uses means. Scope maxima allow easier individual regimes to sit below the binding worst case. Ceilings are rounded upward to six decimals after multiplying calibration values by 1.23.

|Scope|L|M|D|T|C|
|---|---|---|---|---|---|
"""
for scope,idx in zip(['D<224 F6–7','D<224 F8–9','D<224 F10–11','D<224 F12','D≥224','Pooled'],[[0,1],[2,3],[4,5],[6],[7,8,9,10,11],[12]]):
 report+='|'+scope
 for j,y in enumerate(oracle[idx[0]]['limits']):
  x=max(oracle[i]['axes'][j] for i in idx)
  margin=100*(1-x/y)
  assert 15<=margin<=24
  report+=f'|{x:.9f} / {y:.6f} / {margin:.2f}%'
 report+='|\n'
report+='\n|Hard numerical check|Worst error|Limit|Margin|\n|---|---:|---:|---:|\n'
for j,(name,y) in enumerate(zip(['Log ratio','Joint probability','Probability sum','Probability range'],[2e-8,2e-9,1e-10,1e-12])):
 x=max(r['errors'][j] for r in oracle[:-1])
 report+=f'|{name}|{x:.6g}|{y}|{100*(1-x/y):.3f}%|\n'
report+="""
Immutable hashes, compilation, execution, finite outputs, dimensions, unique in-range IDs and weight checks passed in 12/12 regimes per oracle. These are mandatory gates without a tradeoff allowance. Each weight block must sum to one within 1e−10 and respect [0.1/k, 3/k] within 1e−12.

## Control failures

Letters denote failed quality axes. N denotes numerical failure. A dash means pass.

|Regime|nop|standalone|static|deep1024|strong|
|---|---|---|---|---|---|
"""
for i,r in enumerate(oracle):
 report+='|'+r['family']
 for t in tags[2:]:
  row=cases[t][i]
  bad=fail(row)+('N' if any(x>y for x,y in zip(row.get('errors',[]),[2e-8,2e-9,1e-10,1e-12])) else '')
  assert bool(bad)!=row['pass']
  report+='|'+(bad or '–')
 report+='|\n'
report+='\n|Pooled|L|M|D|T|C|\n|---|---:|---:|---:|---:|---:|\n'
for t in tags:report+='|'+t+'|'+ '|'.join(f'{x:.9f}' for x in cases[t][-1]['axes'])+'|\n'
(a/'A-REPORT.md').write_text(report)
p=a/'A-STATUS.json'
s=json.loads(p.read_text())
s.update(status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=sum(not r['pass'] for r in rows[:-1]))
s['real_system_mechanisms'][-1]='bounded weighted progressive posterior compression with cross-time covariance'
p.write_text(json.dumps(s,indent=2)+'\n')
