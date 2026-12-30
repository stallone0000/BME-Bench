import ast,json,re
from pathlib import Path
from datetime import datetime
a=Path(__file__).resolve().parent
import os
os.chdir(a)
t=a.parents[1]/'tasks'/a.name
def read(name):
 s=Path(name+'.log').read_text()
 rows=[ast.literal_eval(l) for l in s.splitlines() if l.startswith('{')]
 assert len(rows)==13 and 'reward=' in s
 return rows,dict(re.findall(r'^(\w+)=([0-9.]+)$',s,re.M))
def native(name):
 f=next(Path('repair/jobs/native-'+name).glob('*/result.json'))
 j=json.loads(f.read_text())
 assert j['reward_valid'] and j['exception_info'] is None and j['verifier_result']['rewards']['reward']==int(name=='oracle')
 return json.loads((f.parent/'verifier/results.json').read_text())['cases']
one,m=read('oracle1')
two,l=read('oracle2')
for alt in [two,native('oracle'),read('oracleCal')[0]]:
 for x,y in zip(one,alt):
  assert x['rms']==y['rms'] and x.get('consistency')==y.get('consistency') and y['passed']
assert not any(x['passed'] for x in native('nop'))
limits=[tuple(map(float,line.split('|')[-3:-1])) for line in (t/'environment/CONTRACT.md').read_text().splitlines() if re.search(r'\| 0\.\d+ \| 0\.\d+ \|$',line)]
assert len(limits)==6
grade=(t/'tests/grade.py').read_text()
for i,key in enumerate(['pooled','limits']):
 assert [x[i] for x in limits]==ast.literal_eval(re.search(key+r'=np.array\((.*)\)',grade)[1])
out=['''# Role A repair · paired-cell dosimetry

## Scope and execution

Reproduced the previous oracle's alkaline record 7 error in previous_oracle.log. The old interval fit treated residuals as though the pulse and detector parameters were known. A coherent displacement could be absorbed into inferred doses. The new inverse fits pulse trend, modulated frequency sweep, jitter and readout drift through the measured-cell sensitivity map. It projects out these uncertain parameters and evaluates six signed disturbances jointly by fixed-seed conditional sampling with quadrature over magnitude. Missing gates and overlapping intervals are retained in the model. It subtracts their posterior mean contribution and refits before the next nonlinear replay. The finite sampling approximation gives reproducible results on this suite. Margins are empirical and do not guarantee performance on new draws.

The 12 frozen records span flash, depletion, acid, alkaline, fractionated and mixed trains. No fixture, seed, physical operator, metric formula, weighting or consistency gate changed. Against b-freeze.sha256 only grade.py differs, in its two limit vectors. The corrected oracle already scored 1.0 under the original limits (oracleCal.log). Worst turnover moved to acid record 4 at 0.008852, with only 11.48% margin at 0.0100. The revised ceiling is 0.0106. Pooled turnover stays at 0.0070. Ten other limits tightened. Alkaline 7 pulse and turnover dropped from 0.012526 and 0.015364 to 0.004372 and 0.007740.

## Physical integration

The fixed bench invokes the edited UnitCell, upstream chunk builder and per-span advance. Each candidate train drives LET interpolation and instantaneous rate scaling during each finite pulse. Both cells carry 15 dynamic species through dark gaps. The solver constructs the quadratic dynamics and three gross rates from the vendored 73-channel mass-action and derivative kernels. Sensitivities propagate on a stiff log-time grid. Target replay integrates gross increments with the state, then the driver calls the upstream rate kernel at the endpoints. Independent verification uses submitted doses and the clipped network. The reference LSODA work warning triggered its existing BDF fallback. All consistency gates passed. See PROVENANCE.md for the source mapping.

The read-only upstream 30 Gy golden check (repair/golden.log) covered 1, 1000 and 1e6 Gy/s at 1% and 5% oxygen. Absolute differences stayed below 1.68e-6 µM oxygen, 2.65e-6 µM peroxide and 3.28e-7 minimum pH. This validates the homogeneous water phantom only.

## Quantitative gates

Headroom is 100 × (1 − error / limit). Worst indices are zero-based. Both Docker runs and the native Harbor oracle agree exactly on every recorded RMS and consistency maximum.

| Axis | Pooled RMS | Limit | Margin | Worst RMS | Record | Limit | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|''']
for key,(p,q) in zip(one[-1]['rms'],limits):
 x=one[-1]['rms'][key]
 y,i=max((r['rms'][key],r['index']) for r in one[:-1])
 assert all(.15<=h<=.24 for h in [1-x/p,1-y/q])
 out.append(f'| {key} | {x:.11g} | {p} | {100*(1-x/p):.3f}% | {y:.11g} | {i} | {q} | {100*(1-y/q):.3f}% |')
out.append('''
| Numerical consistency | Maximum | Limit | Margin |
|---|---:|---:|---:|''')
for key,v,q in zip(['State','Gross increment','Transformed speed'],zip(*(r['consistency'] for r in one[:-1])),[2e-6,2e-6,2e-4]):
 out.append(f'| {key} | {max(v):.10g} | {q} | {100*(1-max(v)/q):.3f}% |')
out.append('''
## Mechanical gates

ARM64 CPU image built from environment (repair/build.log). run-docker.sh used fresh offline containers, two CPUs and a 3 GiB cgroup limit. Both interface smokes passed. All 12 records passed integrity, dose sum and range, finite shape, physical domain and replay consistency checks in both runs. Native Harbor 0.28.0 shared mode returned oracle 1.0 in 20.913 s of verification and nop 0.0 with no exceptions (repair/jobs). The 600 s timeout exceeds 25 times the slower direct Docker oracle.

| Run | Records passed | Failed indices | Pool | Reward | Seconds | Peak MiB |
|---|---:|---|---|---:|---:|---:|''')
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_strong','previous_oracle']
for name in ['oracle1','oracle2']+controls:
 rows,stats=read(name)
 bad=[str(r['index']) for r in rows[:-1] if not r['passed']]
 assert float(stats['reward'])==int(name not in controls)
 out.append(f"""| {name} | {12-len(bad)} | {', '.join(bad) or 'none'} | {'pass' if rows[-1]['passed'] else 'fail'} | {stats['reward']} | {int(stats['elapsed_ms'])/1000:.3f} | {int(stats['peak_bytes'])/2**20:.2f} |""")
out.append('''
Nop leaves the stubs intact. Standalone supplies an independent chemistry executable and leaves the required library unimplemented. Both fail at driver execution. Static gives the correct replay for nominal doses. The strong baseline estimates a continuous carrier with phase and amplitude slopes, pulse deviations, nuisance drift and robust iterative weights through full sensitivities. Independent strong uses implicit sensitivity transport and robust free pulse estimation. Previous oracle uses a swept carrier and interval detection. All four integrated controls pass physical consistency. Per-run logs and a-controls contain the evidence and implementations.

| Strong baseline failure | Axes |
|---|---|''')
strong=read('strong_competent_baseline')[0]
for r in strong:
 if not r['passed']:out.append(f"""| {r['index']} {r['family']} | {', '.join(r['failed_axes'])} |""")
assert sum(len(r['failed_axes'])>=2 for r in strong[:-1])>=4
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
status=json.loads(Path('repair/prior/A-STATUS.json').read_text())
status.update(status='ready_for_b',wrong_controls_failed=len(controls),strong_baseline_failed_regimes=sum(not r['passed'] for r in strong[:-1]))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
import hashlib,tomllib
files=sorted(p for p in t.rglob('*') if p.is_file())
for p in files:
    if p.suffix=='.py':ast.parse(p.read_text())
    if p.suffix=='.toml':tomllib.loads(p.read_text())
    assert not re.search(rb'github|gitlab|tonneau|radiopyo|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|ae1fcc|arxiv|biorxiv|Labarbe|Heuskin|Lucas|Physics in Medicine|Decoding the chemistry|10\.1088',p.read_bytes(),re.I),p
public=[p for p in files if t/'environment' in p.parents or p.parent==t]
hand=a/'PUBLIC-HANDOFF.md'
hand.write_text(hand.read_text().split('```text')[0]+'```text\n'+''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in public)+'```\n')
print(len(public),'public files;',len(files),'total')
