from read2 import *
import hashlib,subprocess
subprocess.run(['sha256sum','-c',str(a/'freeze2.sha256')],cwd=d,check=True)
subprocess.run(['sha256sum','-c',str(a/'controls2.sha256')],cwd=a,check=True)
subprocess.run([sys.executable,str(a/'audit.py')],check=True)
def load(tag):
    run=read(a/'r2-logs'/(tag+'.log'))
    assert run['counts']['total']==39 and run['reward']==float(run['counts']['pass']==39)
    return run
arch=load('archived')
prior=json.loads((a/'round1/harbor-winner.json').read_text())
assert rows(arch)==rows(prior) and arch['reward']==float((a/'round1/harbor-reward.txt').read_text())==1.
for fname,size in [('column.py',16438),('network.py',2122)]:
    v=(a/'a-controls/r1_winner'/fname).read_bytes()
    assert len(v)==size
    if fname=='column.py': assert (a/'a-controls/r1_reconnected'/fname).read_bytes().startswith(v)
ctrls=['r1_winner','r1_reconnected','strong_competent_baseline','one_shot','registered_two_stage','decoupled_or_static','standalone_bypass','nop']
neg={name:load(name) for name in ctrls}
assert all(v['reward']==0 for v in neg.values())
assert neg['r1_winner']['metrics']['sha256']['theta']==neg['r1_reconnected']['metrics']['sha256']['theta']
assert neg["strong_competent_baseline"]["counts"]["fail"]==25
assert any("did not invoke" in c["detail"] for c in neg["standalone_bypass"]["cases"])
assert any("NotImplementedError" in c["detail"] for c in neg["nop"]["cases"])
assert any(c["id"]=="main_replay_consistency" and not c["passed"] for c in neg["r1_winner"]["cases"])
assert neg['r1_reconnected']['families']['F0_main_contract_physics']['pass']==3
for key in ctrls[:6]:
    assert all(neg[key]['families'][name]['fail']>0 for name in names)
for key in ctrls[1:6]:
    assert all(v['fail']==0 for n,v in neg[key]['families'].items() if n.startswith('F0'))
seeds=[62901863,31850947]
pos={tag:load(tag) for tag in ['dev','repeat']+['fresh'+str(s) for s in seeds]}
assert all(v['reward']==1. for v in pos.values())
assert pos['dev']['metrics']['sha256']==pos['repeat']['metrics']['sha256']
assert rows(pos['dev'])==rows(pos['repeat'])
assert len({v['metrics']['sha256']['theta'] for v in pos.values()})==3
hr=[v for run in pos.values() for row in margins(run) for v in row]
rt=min(600/v['wall'] for v in pos.values())
wt=min(540/v['metrics']['timing']['wall_sec'] for v in pos.values())
print('headroom',min(hr),max(hr),rt,wt)
assert min(hr)>=15 and max(hr)<=24 and min(rt,wt)>=4
report=[(a/'intro2.md').read_text().strip()]
def line(v=''):report.append(v)
line('''
### Docker negative controls

Failures by regime count breached ceilings out of five. A dash indicates a worker contract failure before accuracy scoring. The final column lists pooled losses in the contract order of decay, adaptation, tonic, population and evoked.

| Control | Reward | Checks passed | Rest | Adaptation | Inhibition | Fast | Pool | Pooled losses |
|---|---:|---:|---:|---:|---:|---:|---:|---|''')
for who,data in neg.items():
    losses='pooled' in data['metrics']
    vals=', '.join(f'{v:.4f}' for v in rows(data)[4]) if losses else '—'
    per=' | '.join(str(data['families'][name]['fail']) if losses else '—' for name in names)
    line(f"| {who} | {data['reward']:.1f} | {data['counts']['pass']}/39 | {per} | {vals} |")
line('''
The unchanged Round 1 winner fails the new physical replay. With corrected replay, exactly the same estimated field tensor still fails all four regimes and the pool. The stronger registration baseline passed all 14 structural checks and breached all 25 continuous caps. The standalone implementation uses the local equations without calling the supplied operator and fails the required call checks. The starter raises NotImplementedError.

### Docker oracle runs

| Run | Checks passed | Reward | Verifier s | Main s | Identify s | Replay s | Combined peak RSS MiB | Margin range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for tag,data in pos.items():
    m=[v for row in margins(data) for v in row]
    tm=data['metrics']['timing']
    line(f"| {tag} | {data['counts']['pass']}/39 | {data['reward']:.1f} | {data['wall']:.3f} | {tm['wall_sec']:.3f} | {tm['identify_sec']:.3f} | {tm['replay_sec']:.3f} | {tm['total_rss_mib']:.1f} | {min(m):.2f}% to {max(m):.2f}% |")
line(f'''
The slowest verifier retained {rt:.2f}× runtime headroom and the slowest main worker retained {wt:.2f}×. All measured loss margins lie between {min(hr):.2f}% and {max(hr):.2f}%. Dev and repeat matched byte-for-byte on the complete main estimates and both trajectories.

### Measured losses and margins

| Cohort and regime | Decay | Adaptation | Tonic | Population | Evoked |
|---|---:|---:|---:|---:|---:|''')
for tag,data in pos.items():
    if tag=='repeat':continue
    for name,r,m in zip(names,rows(data),margins(data)):
        line(f"| {tag} · {name} | "+' | '.join(f'{v:.6f} ({pct:.2f}%)' for v,pct in zip(r,m))+' |')
line('''
### Reproduction and handoff

The image was built from the final environment using the tag bmebench-a-bme-231-naturecomput-a-computational-appro:r2. Historical archive replay uses archived2.sh. From this directory, run plan2.sh separately with verification, negative, old and bridge under Bash to reproduce the final suites. run2.sh uses named disposable containers, two CPUs, two threads per numeric library, 4096 MiB and no network. Each run copies the hidden suite into its own ephemeral filesystem. The host task and archived benchmark are unchanged by verification. Use summary2.py to verify the digests, archived trial equivalence, oracle margins, repeats, negative controls and runtime limits. The scripts and control implementations stay private. The solver-facing files are listed in PUBLIC-HANDOFF.md.

The reported margins cover the measured cohorts. Generalization to future independent generators and success rates of new frontier attempts remain unmeasured. The synthetic acquisition settings are part of the difficulty calibration. Changing spatial contrast, signal quality or coverage can change identifiability even when tensor shapes are preserved.
''')
status=json.loads((a/'round1/A-STATUS.json').read_text())
status['real_system_mechanisms'] += ['Activity-dependent receptor capture, reversible release and irreversible trapping in a finite common bath','Unknown four-site acquisition registration and anatomical tract replay']
status.update(status='ready_for_b',round=2,wrong_controls_failed=len(neg),oracle_runs=len(pos),dev_seed=2537291,validation_seeds=seeds,headroom_percent=[round(min(hr),4),round(max(hr),4)],verifier_headroom=round(rt,3),worker_headroom=round(wt,3),control_rewards={k:v['reward'] for k,v in neg.items()},oracle_rewards={k:v['reward'] for k,v in pos.items()},oracle_main_sha256=pos['dev']['metrics']['sha256'],evidence='r2-logs/',freeze='freeze2.sha256',strong_baseline_failed_regimes=4,archived_winner_reward=arch['reward'])
(a/'A-REPORT.md').write_text('\n'.join(report))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
