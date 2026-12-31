from final_report import *
import hashlib
old=json.loads((here/'old/A-STATUS.json').read_text())
old.update(round=1,status='ready_for_b',wrong_controls_failed=5,strong_baseline_failed_regimes=runinfo['strong_competent_baseline']['failed_regimes'],r0_reproduction_reward=reward('reproduce'),r0_winner_reward=reward('final/r0_winner'),metrics=list('ABCDEF'),exposure_regimes=5,scored_pairs=60,oracle_dev_reward=runinfo['dev']['reward'],oracle_fresh_reward=runinfo['validation']['reward'],runs=runinfo)
old['real_system_mechanisms']+=['depth-resolved stage and color drift','correlated bead association errors','causal scanner correction before each pyramid level']
old['runtime_headroom_against_480s']=min(480/runinfo[k]['elapsed_sec'] for k in ('dev','validation','regression'))
old['receipts']='r1/final'
old['task_sha256']={str(p.relative_to(t)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(t.rglob('*')) if p.is_file()}
old['dev_base_seed']=4216000
old['blind_base_seed']=58421600
for run in ('dev','validation','regression'):
    print(run,outliers(scores(final(run))))
    assert runinfo[run]['reward']==1
    assert not outliers(scores(final(run)))
assert old['runtime_headroom_against_480s']>=4
(a/'A-REPORT.md').write_text(r)
(a/'A-STATUS.json').write_text(json.dumps(old,indent=2)+'\n')
