from check import *
from itertools import chain
r=root/'r1'
tag='bmebench-a-'+status['task_id']+':r1'
runs=["locked/"+k for k in ("dev","dev_repeat","blind","blind_repeat")]
ctrl={k:"locked/"+k for k in ("r0_winner","strong_competent_baseline","decoupled_or_static","standalone_bypass","nop","full_huber")}
def reward(key):
    return float(re.search(r'reward ([0-9.]+)',log(key))[1])
def seed(key):
    s=re.search(r'seed (\S+)',log(key))[1]
    return 1823041 if s=='default' else int(s)
for key in runs:
    assert reward(key)==1 and evidence(key)['counts']['pass']==92
    assert summary(key)['hard_violations']==0
    assert wall(key)<=240 and summary(key)['wall_sec']<=225
    assert 'interface OK' in log(key)
    assert all(15<=m<=24 for m in chain(*margins(key))), (key,margins(key))
    assert [v['limit'] for v in summary(key)['max_regime'].values()]==list(limits()[1].values())
for k1,k2 in zip(runs[::2],runs[1::2]):
    assert summary(k1)['regimes']==summary(k2)['regimes']
    assert seed(k1)==seed(k2)
    assert evidence(k1)['cases'][-80:]==evidence(k2)['cases'][-80:]
assert seed(runs[0])!=seed(runs[-1])
for key in ctrl.values():
    assert reward(key)==0 and evidence(key)['counts']['fail']
    if 'regimes' in summary(key):
        assert [v['limit'] for v in summary(key)['max_regime'].values()]==list(limits()[1].values())
assert len(fails(ctrl['strong_competent_baseline']))>=4
assert len(fails(ctrl['r0_winner']))==12
assert len(fails(ctrl['full_huber']))>=4
assert reward('replay')==1
for key in [ctrl['strong_competent_baseline'],ctrl['r0_winner']]:
    assert summary(key)['hard_violations']==0
    for c in evidence(key)['cases']:
        assert c['passed'] != c['family'].startswith(('R','pooled'))
assert 'interface OK' in log(ctrl['standalone_bypass'])
assert seed('locked/blind')==int((r/'locked/unseen.seed').read_text())

for s in (r/'locked/final.sha256').read_text().splitlines():
    h,p=s.split()
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
def nums(row):
    return ' | '.join(f'{x:.7g}' for x in row)
out=[(r/'intro.md').read_text()]
def put(line=''):
    out.append(line)
put('## Reference results')
put()
put('Each run used the requested ARM64 image tag, --rm, two CPUs, the four thread caps at 2, a 3 GiB cgroup and disabled networking. Times include container startup, installation, smoke and verification. Candidate times include interpreter startup. Peak is recorded for the entire cgroup. The candidate also passed the 3072 MiB RSS check. The repeat pairs have identical unrounded scores across all 72 regime cells and zero physical violations. Each run passed all 92 checks.')
put()
put('| Log stem | Seed | Reward | Wall s | Candidate s | Peak MiB | 960 s / wall |')
put('|---|---:|---:|---:|---:|---:|---:|')
for key in runs:
    peak=int(re.search(r'peak (\d+)',log(key))[1])/2**20
    put(f"| {key} | {seed(key)} | 1.0 | {wall(key)} | {summary(key)['wall_sec']} | {peak:.1f} | {960/wall(key):.2f}× |")
put()
put('Headroom is 100 × (1 − error / ceiling) in percent. Worst uses the maximum regime mean separately for each metric. Every individual regime must pass. Values below are rounded for display.')
put()
header='| Scope | Position | Normal | Acceleration | Volume | Strain | Timing |\n|---|---:|---:|---:|---:|---:|---:|'
put(header)
for i,lab in enumerate(['Pooled','Worst']):
    put(f'| {lab} limit | {nums(limits()[i].values())} |')
    for key in runs[::2]:
        put(f'| {key} {lab} | {nums(errors(key)[i])} |')
        put(f'| Margin % | {nums(round(x,3) for x in margins(key)[i])} |')
put()
put('## Adversarial controls')
put()
put('The five workspace edits in the successful trajectory were replayed on the archived starter. See a-controls/r0_winner/README.md for source and result hashes. The untouched replay scored 1.0 under archived tests and matched the original pooled and maximum metrics plus each of the 72 reported regime errors. Round 1 uses that same file and entry point. Its two-array answer remains legal.')
put()
put('| Control | Log stem | Reward | Passed checks | Failing regimes | Wall s |')
put('|---|---|---:|---:|---:|---:|')
for label,key in ctrl.items():
    counts=evidence(key)['counts']
    n=len(fails(key)) if 'regimes' in summary(key) else 'No posterior'
    put(f"| {label} | {key} | {reward(key)} | {counts['pass']}/{counts['total']} | {n} | {wall(key)} |")
put()
put(header)
for label,key in ctrl.items():
    if 'regimes' in summary(key):
        put(f'| {label} pooled | {nums(errors(key)[0])} |')
put()
put('On all 960 subjects both the old winner and the upgraded baseline met the interface, repeatability and physical checks. Each failed all 72 regime and six pooled comparisons. This is a numerical failure with valid decoded surfaces. The raw per-regime numbers are in the summary.regimes field of each JSON result.')
put()
put('The old winner uses joint clock and code inference, robust arc and jump handling, pose and radial marginalization, and physical repair. It has no phase likelihood and treats temporally shared views as instantaneous. The upgraded baseline handles both streams, circular packet selection, polarity, packet references, wrapped residuals, robust phase ghosts, centered clocks and both ventricles. It uses a spatially constant background within a packet. The additional full_huber control also estimates the spatial gradients. It uses a conventional annealed Huber likelihood for wrapped residuals, leaving component and slice-frame corruption in a single error model. The decoupled control fits a regularized motion model per chamber at nominal time. The standalone implementation exercises its own smoke path successfully but leaves the required posterior unimplemented. The no-op leaves the starter untouched.')
put()
put('## Reproduction')
put()
put('From this directory, rebuild with the exact tag before running the private scripts. Each invocation copies the tests into a disposable container. A numeric seed substitutes only MASTER_SEED in that copy. Log stems below can be changed to avoid overwriting evidence.')
put()
put('```bash')
put(f"docker build -t {tag} ../../tasks/{status['task_id']}/environment")
put('r1/audit.sh')
put('r1/run.sh archived_recheck archived r0_winner')
put('r1/run.sh dev_recheck default oracle')
put(f'r1/run.sh blind_recheck {seed(runs[-1])} oracle')
for label in ctrl:
    put(f'r1/run.sh {label}_recheck default {label}')
put(f'docker rmi -f {tag} || true')
put('```')
put()
put('Full reports, rewards, timings and frozen hashes are in r1/. The assertions in r1/report.py compare public limits, verifier constants, full precision regime means, timing and repeatability. No external solver was run for Round 1. Role B should review and test independently.')
m=list(chain.from_iterable(chain(*margins(key)) for key in runs))
status.update(round=1, status='ready_for_b', wrong_controls_failed=len(ctrl),strong_baseline_failed_regimes=len(fails(ctrl['strong_competent_baseline'])), r0_winner_reward=0.0, r0_replay_reward=1.0, oracle_rewards={k:reward(k) for k in runs},seeds=sorted({seed(k) for k in runs}),headroom_percent=[round(min(m),4),round(max(m),4)],min_wall_factor=round(960/max(map(wall,runs)),3),regimes=12,subjects_per_regime=[60]*11+[300],report='A-REPORT.md')
status['real_system_mechanisms']+=['slice-dependent temporal view sharing and wrapped oblique displacement encoding with latent packet changes','continuous projected face orientation on the periodic mesh']
(root/'A-REPORT.md').write_text('\n'.join(out)+'\n')
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
