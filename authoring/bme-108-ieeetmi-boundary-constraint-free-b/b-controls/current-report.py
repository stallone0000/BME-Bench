from pathlib import Path
import json,datetime
a=Path(__file__).resolve().parents[1]
b=a/'b-controls'
j=a.parents[1]/'synth/b-verify-jobs'
read=lambda p:json.loads(p.read_text())
runs={}
times={}
for mode in ('oracle','nop'):
 p=next((j/(a.name+'-'+mode)).glob('*/verifier/results.json'))
 trial=read(p.parents[1]/'result.json')
 assert trial['exception_info'] is None
 dt=lambda k:datetime.datetime.fromisoformat(trial['verifier'][k].replace('Z','+00:00'))
 times[mode]=(dt('finished_at')-dt('started_at')).total_seconds()
 assert float(p.with_name('reward.txt').read_text())==trial['verifier_result']['rewards']['reward']==float(mode=='oracle')
 runs[mode]=read(p)
for mode in ['standalone-bypass','decoupled','strong-competent-baseline','vector']:
 p=b/'current'/mode/'logs/verifier/results.json'
 runs[mode]=read(p)
 assert float(p.with_name('reward.txt').read_text())==float(mode=='vector')
def pooled(mode):return runs[mode]['cases'][-1]['metrics']
limits=dict(zip(pooled('oracle'),[.225,.48,.053,.0084,.5]))
defect=f"Competent vector Gaussian solver scored 1.0 on 12/12 phantoms and the pool. In Target, Excursion, Normal, Strain, Tail order, oracle {list(pooled('oracle').values())}, vector baseline {list(pooled('vector').values())}, pooled limits {list(limits.values())}. The archived axial winner failed 6/12 phantoms and the pool."
status=dict(status='needs_a_repair',task_id=a.name,defects=[defect],harbor_oracle_reward=1.,harbor_nop_reward=0.,oracle_verify_sec=times['oracle'],total_hidden_cases=12,wrong_controls_failed=4,strong_baseline_reward=1.)
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
out=['''# Role B independent verification

**Needs Role A repair.** The new vector control beats the reference on all five pooled errors. It passes every per-case limit, the pool and all physical checks. The previous winning strategy now fails. The suite stayed frozen after this result.

## Design and integrity

The public manifest matched all 15 files. Review found no identifying or provenance leaks, and the authorized ARM64 physics image retains root. The supplied FEM3DD assembly, moving triangle projection and registration loop execute in a static C++ engine. The contract specifies inclusive ceilings, interpolation, weighting and valid input bounds. No scoring ambiguity was found.

The previous tests were moved aside unread. The new verifier was frozen before solution inspection. Digests are in b-controls/frozen.sha256. The verifier checks the fixed engine and Makefile against hashes, copies only sources into an empty build directory, and runs a serial build as an unprivileged user. Each fresh process runs inside a chroot with a socket filter, a 2560 MiB address-space cap, a 30 s timeout and a 1 MiB output cap. The build gets 150 s. Controls ran offline with a 3 GiB container cap. The public TOML specifies 4096 MiB and omits an explicit network policy. No public files were changed.

Two equally weighted phantoms per family use seeded asymmetric tetrahedral meshes, independent balanced oblique contacts, rigid offsets, six shuffled load levels, a persistent blind patch, incomplete crops and clustered plus scattered returns. The oblique family has 4 mm bulk shifts, occlusion retains about 44% per view before masking, stiff uses Poisson ratio 0.49, cluster has 18% contamination, focal uses nominal 32 mm contacts and heteroscedastic includes a 1.75 mm noise frame. Elastic RMS ranges from 0.51 to 0.57 mm per column. This independent distribution leaves substantial slack. These findings apply to this suite.

SciPy assembles the isotropic stiffness independently. The grader tests both equilibrium columns, interior forces, finite magnitudes, determinant and principal stretches at seven levels. It evaluates 256 embedded targets across three levels, excursion, area-weighted normal error, symmetric strain and the interpolated tail. All truth fields scored zero with valid physics. Empty, extra, nonfinite and over-limit outputs were rejected on all 12 fixtures. Injected interior force and excessive expansion triggered the expected checks. No malformed scan inputs were graded.

## Native Harbor 0.28.0

Both Docker jobs completed with zero exceptions. Trial verifier durations include compilation.
''']
for m,v in times.items():out.append(f"- {m} scored {float(m=='oracle')} in {v:.6f} s.")
out.append(f"The 600 s budget is {600/times['oracle']:.2f} times the oracle duration.\n\n## Discrimination\n\nThe 13 reported checks comprise 12 physical cases and one mandatory pool. Family counts exclude the pool.\n\n|Run|Case pass/fail|Families passed|Pool misses|Reward|\n|---|---|---|---|---|")
for m,r in runs.items():
 c=r['cases']
 assert len(c)==13 and all('physics' in v for v in c[:-1])
 p=sum(v['pass'] for v in c[:-1])
 fam=sum(v['fail']==0 for k,v in r['families'].items() if k!='pooled')
 out.append(f"|{m}|{p}/{12-p}|{fam}/6|{', '.join(c[-1]['failed']) or 'none'}|{float(not r['counts']['fail'])}|")
out.append('''
The standalone binary emits zero fields and is ignored by the rebuild. The decoupled control estimates one robust translation. The archived strong-competent-baseline uses 48 axial radial basis functions per column. The new vector control uses 36 farthest-point centers, each with three Gaussian force directions, transverse scale 0.32, rigid modes, net force and torque removal, equilibrium solves and robust joint point-to-plane updates. Its success triggers the repair rule.

From the repository root run bash authoring/'''+a.name+'''/b-controls/current.sh with the desired non-Harbor run name. Raw control records are in b-controls/current. Native records are in synth/b-verify-jobs under the task ID with -oracle and -nop suffixes.

## Accuracy and headroom

Headroom is 100 × (limit − oracle) / limit. Case rows use each solver’s worst value independently.

|Scope|Metric|Oracle|Vector|Limit|Oracle headroom|
|---|---|---:|---:|---:|---:|''')
for scope,ls in [('Pool',limits.values()),('Case',[.29,.58,.083,.012,.65])]:
 for k,l in zip(limits,ls):
  val=lambda m:pooled(m)[k] if scope=='Pool' else max(c['metrics'][k] for c in runs[m]['cases'][:-1])
  x=val('oracle')
  out.append(f'|{scope}|{k}|{x:.9f}|{val("vector"):.9f}|{l}|{100*(1-x/l):.2f}%|')
  assert x<=.85*l
out.append('\n'+defect)
(a/'B-REPORT.md').write_text('\n'.join(out)+'\n')
