import json,datetime as dt
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent
d=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
read=lambda p: json.loads(p.read_text())
report=['''# Role B independent verification

**Needs Role A repair.** The submitted oracle completed all frames but missed the public scale, visible and silhouette limits. Revisit joint scale and deformation estimation on broad, overlapping smooth responses. Keep the evaluation thresholds fixed. The strong classical solver also failed, although it was more accurate than the oracle on five pooled metrics.

## Blind design and integrity

The public inventory matched all handoff digests and contained no identifying provenance. The prescribed imaging image defaults to root. Both the contract and task configuration require CPU execution. The fixed upstream depth lifting, matching confidence, weighted Procrustes, Euler correction and gated deformation pyramid participate in reconstruction. This is a mesh registration pipeline with a synthetic observation model.

I moved the earlier tests aside unread and wrote the generator, grader and worker before opening the solution. The first launch revealed that Python could not enumerate the temporary source directory. I changed its permissions from 0711 to 0755 and restored verifier log readability on cleanup. The generator, scoring and thresholds stayed frozen. Final digests are in b-controls/frozen.sha256. Prior runs were moved aside after automatic approval review rejected recursive deletion.

Each group has 1,000, 1,321 and 1,600 vertex closed meshes with independently seeded shape, motion and acquisition draws. Groups cover oblique cameras, both scale endpoints, inverted roll, clipping, wide instrument occlusion, dropout, descriptor decoys, range spikes, correlated drift, focal load and combined degradation. All have equal weight. Six frame metrics, edge ratios, normal consistency, depth and mask validity are mandatory. Each group and the full pool have separate mean limits.

The grader checks fixed source hashes, regenerates observations, runs a fresh unprivileged worker and replays numeric states with trusted operators. It samples container memory every 50 ms during execution against 3 GiB and limits the worker to 480 s. Sampling may miss short peaks. Independent checks in b-controls/check.py verified two uses per edge, clean self-scores, malformed replay rejection and 2,304 ray intersections within 1e-7 mm. Projection of clean motion onto the supplied modes stayed within all final geometry limits. That diagnostic uses hidden truth and measures representability only.

## Native Harbor 0.28.0 and Docker controls

| Run | Reward | Passed | Failed | Harbor verifier seconds | Exceptions |
|---|---:|---:|---:|---:|---:|''']
data={}
for key in ['oracle','nop','standalone-bypass','static','archived','strong-competent-baseline','light']:
    duration=exceptions='—'
    if key in ('oracle','nop'):
        p=next((jobs/(d+'-'+key)).glob('*/verifier'))
        trial=read(p.parent/'result.json')
        assert trial['exception_info'] is None
        exceptions=0
        v=trial['verifier']
        duration=(dt.datetime.fromisoformat(v['finished_at'])-dt.datetime.fromisoformat(v['started_at'])).total_seconds()
        if key=='oracle': seconds=duration
    else: p=b/key/'verifier'
    data[key]=r=read(p/'results.json')
    c=r['counts']
    reward=float((p/'reward.txt').read_text())
    assert reward==0
    report.append(f"| {key} | {reward} | {c['pass']} | {c['fail']} | {duration} | {exceptions} |")
report.append(f'''
The 600 s timeout is {600/seconds:.2f} times the oracle verifier duration. The oracle worker peaked at {data['oracle']['cases'][0]['peak_bytes']} sampled bytes. Native trial records are under synth/b-verify-jobs in the task's oracle and nop job directories.

The bypass replaced the adapter and failed immediately. Static registration uses robust rigid alignment with no deformation. Archived repeats the prior winning solver. Strong uses robust similarity fitting, local triangle descriptor interpolation and iteratively reweighted joint optimization of 29 parameters. It missed inverted frame 1 scale (0.3302744849924655% vs 0.246%), focal load group silhouette (0.10643221436519672% vs 0.098%) and both pooled axes. Light reduces the coefficient penalty from 0.15 to 0.025. Scripts and raw results are in b-controls.

## Continuous checks

Headroom is 100 × (limit − oracle) / limit. Each group and frame row shows the worst value independently for each solver. Comparisons use unrounded values.

| Scope | Metric | Oracle | Strong | Limit | Oracle headroom |
|---|---|---:|---:|---:|---:|''')
def axes(k,scope):
    rows=[c['errors'] for c in data[k]['cases'][1:] if (0 if c['name']=='pooled' else 2 if '/' in c['name'] else 1)==scope]
    return list(map(max,zip(*rows)))
for i,scope in enumerate(['Pooled','Group','Frame']):
    for name,x,y,z in zip(['Pose mm','Material mm','Visible mm','Silhouette %','Strain %','Scale %'],axes('oracle',i),axes('strong-competent-baseline',i),data['oracle']['limits'][i]):
        report.append(f'| {scope} | {name} | {x} | {y} | {z} | {100*(1-x/z):.2f}% |')
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(dict(status='needs_a_repair',task_id=d,defects=[
'ORACLE_FAILED: native Harbor scored 0.0 with 23/50 checks passed. Pooled visible error 0.5000541136388741 mm exceeds 0.365 mm, silhouette loss 0.07392574137236566% exceeds 0.071%, and scale error 0.2643889619007387% exceeds 0.1%.',
'ORACLE_HEADROOM: pooled material error 0.618179627382195 mm has only 10.41% margin against 0.69 mm. See B-REPORT.md for group and frame failures.'],harbor_oracle_reward=0.,harbor_nop_reward=0.,oracle_verify_sec=seconds,total_hidden_cases=50,wrong_controls_failed=4,archived_reward=0.,independent_oracle_verified=False),indent=2)+'\n')
