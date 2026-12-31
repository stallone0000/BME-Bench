from pathlib import Path
import re,ast,json
home=Path(__file__).resolve().parent
root=home.parents[1]/'tasks'/home.name
out=[(home/'architecture.md').read_text()]
add=out.append
source=(root/'tests/grade.py').read_text()
def limits(k):
    return ast.literal_eval(re.search('^'+k+r' = np.array\((.*)\)',source,re.M)[1])
limits1,limits2=limits('LIMIT'),limits('WORST')
def load(k):
    s=(home/'results'/(k+'.log')).read_text()
    reward=int(re.search('^reward ([01])',s,re.M)[1])
    if 'integration failure' in s: return dict(reward=reward)
    r=re.search(r'pool \[(.*?)\] max \[(.*?)\] fp (\S+)',s)
    rows=[list(map(float,u.split())) for u in re.findall(r'^\d+ \[(.*)\]',s,re.M)]
    assert len(rows)==15
    t,m=re.search(r'seconds (\S+) peak (\d+)',s).groups()
    return dict(reward=reward,pool=list(map(float,r[1].split())),worst=list(map(float,r[2].split())),
                fp=float(r[3]),rows=rows,time=float(t),mem=int(m)/2**20,
                misses=int(re.search('complete misses (\\d+)',s)[1]))
def cells(x): return ' | '.join(f'{y:.7f}' for y in x)
def failure(row,lim):
    return [k for k,v,c in zip(['WT','TC','ET','completion','gradient'],row,lim) if v>c]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
add('## Negative controls\n')
add('All four controls ran on clean installs in separate offline containers. The first two fail before scoring because both extensions must be changed. The detached implementation writes a standalone nearest-tissue predictor. The static control corrects one gain per contrast and sends the same pointwise evidence to both branches.\n')
add('| Control | Reward | WT | TC | ET | Completion | Gradient | Regimes over any cap | Regimes over ≥2 caps |')
add('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for k in controls:
    record=load(k)
    assert record['reward']==0
    if 'pool' not in record:
        add(f'| {k} | 0.0 | — | — | — | — | — | integration | — |')
    else:
        failed=[failure(row,limits2) for row in record['rows']]
        anycount=sum(bool(x) for x in failed)
        multi=sum(len(x)>=2 for x in failed)
        add(f"| {k} | 0.0 | {cells(record['pool'])} | {anycount} | {multi} |")
assert multi>=4 and len(failure(record['pool'],limits1))>=2
add('\nStrong control regime means and exceeded caps in verifier order.\n')
add('| Mask in T1c,T1,FLAIR,T2 order | WT | TC | ET | Completion | Gradient | Over |')
add('|---|---:|---:|---:|---:|---:|---|')
for bits,row,miss in zip([1,2,4,8,3,5,9,6,10,12,7,11,13,14,15],record['rows'],failed):
    add('| '+format(bits,'04b')[::-1]+' | '+cells(row)+' | '+(', '.join(miss) or '—')+' |')
add(f"\nThe strong control had {record['misses']} complete misses and maximum normal false-positive fraction {record['fp']:.7f}. Its pooled failures were {', '.join(failure(record['pool'],limits1))}. The status count uses the stricter multi-axis failure definition.")
add('\n## Reference replay\n')
runs={k:load(k) for k in ['dev1','dev2','fresh1','fresh2','holdout1','holdout2','blind1','blind2','regression']}
for key in ['dev','fresh','holdout','blind']:
    for field in ['rows','pool','worst','misses','fp']:
        assert runs[key+'1'][field]==runs[key+'2'][field]
add('Development, stress, additional holdout and final blind suites each ran twice consecutively in fresh containers. The earlier failure seed also ran once as a separate regression test. All 75 printed regime means and both sets of summary errors matched across repeats within each suite. Development seed 911763 used tests/test.sh. Stress seed 81264731, additional holdout 56422790 and final blind seed 4729061 used the same grade.py with a seed override. Scores and limits are dimensionless except gradient intensity per mm. Headroom is 100 × (limit − loss) / limit, using the worst of 15 regime means for maximum rows.\n')
add('| Axis | Limit | Dev | Margin | Stress | Margin | Holdout | Margin | Blind | Margin |')
add('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
for kind,lim in [('pool',limits1),('worst',limits2)]:
    for metric,c,v,w,h,b in zip(['WT','TC','ET','completion','gradient'],lim,runs['dev1'][kind],runs['fresh1'][kind],runs['holdout1'][kind],runs['blind1'][kind]):
        add(f'| {kind} {metric} | {c} | {v:.8f} | {100*(1-v/c):.2f}% | {w:.8f} | {100*(1-w/c):.2f}% | {h:.8f} | {100*(1-h/c):.2f}% | {b:.8f} | {100*(1-b/c):.2f}% |')
pooled=[100*(1-v/c) for r in runs.values() for v,c in zip(r['pool'],limits1)]
assert min(pooled)>=15 and max(pooled)<=24
add(f'\nAcross all suites, all five pooled axes have {min(pooled):.2f}% to {max(pooled):.2f}% headroom. Development and stress meet the 15%–24% target on all five regime maxima. The additional holdout has 25.84% headroom for the ET maximum. The final blind run has 9.58% headroom on the TC maximum (T2 alone) and 24.91% on the ET maximum. These secondary ceilings all passed. The blind test is reported without recalibration.')
r=runs['regression']
add('\nRegression 37518062 passed the revised limits. In table order, pooled losses were '+', '.join(f'{v:.7f}' for v in r['pool'])+' and maxima were '+', '.join(f'{v:.7f}' for v in r['worst'])+'.')
add('\n| Run | Reward | No overlap (must be 0) | Max normal FP (≤2%) | Seconds | 600 s factor | Cgroup peak MiB |')
add('|---|---:|---:|---:|---:|---:|---:|')
for k,r in runs.items():
    add(f"| {k} | {r['reward']}.0 | {r['misses']} | {r['fp']*100:.3f}% | {r['time']:.2f} | {600/r['time']:.2f}× | {r['mem']:.2f} |")
add('\nSuccessful runs also passed all mandatory file, method, shape, finite value, evidence normalization, image range and label checks. The single categorical output enforces nesting. These are binary conditions. Normal false positives are a per-exam safety guard, separate from the five optimized axes. The Docker memory cap is 3 GiB without swap. Cgroup peaks include the worker and verifier. CPU execution used zero VRAM. Timing covers the evaluation loop including worker startup, excluding image creation and installation. Raw logs are under results/.')
add('\n## Reproduction and limits\n')
add('Run build.sh, check.sh, blind.sh, run.sh score, run.sh regression 37518062, run.sh regression 56422790 and run.sh probe from this authoring directory. Private run.sh uses the mandated image tag, two CPUs, four thread limits, automatic removal, no networking and the same read-only tests and solution mounts each time. Public hashes are in PUBLIC-HANDOFF.md. These checks establish discrimination against the measured controls. No independent role-B or frontier-model trial has been performed here.')
(home/'A-REPORT.md').write_text('\n'.join(out)+'\n')
assert all(r['reward']==1 and r['time']<=120 and r['mem']<3072 for r in runs.values())
seed=json.loads((home/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain='T03_MIC',stack='imaging-gpu',gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
            'heteromodal Gaussian posterior fusion', 'stabilized matrix memory on 3D spatial lines',
            'paired channel and spatial gating', 'joint partial-volume completion and nested glioma segmentation'],
            wrong_controls_failed=4,strong_baseline_failed_regimes=multi)
(home/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
