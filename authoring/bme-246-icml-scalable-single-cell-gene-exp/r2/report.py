from check import *
import tomllib
dev='dev-locked'
fresh='unseen1'
oracle_runs=[dev,fresh,'unseen2']
arms=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
results={run:read(run) for run in oracle_runs+arms}
for name in oracle_runs:
    result=results[name]
    assert result['reward']==1 and result['counts']['pass']==67
    assert metric_limits(name)==limits
assert raw('calibrate')==raw('dev1')==raw(dev)
assert raw(fresh)==raw('unseen2')
for r in ['Clock bursts','Spectral shift','Fragmented tissue']:
    assert raw(fresh)[r]==raw('holdout1')[r]
assert raw(fresh)['Sparse index']!=raw('holdout1')['Sparse index']
assert raw('holdout1')==raw('holdout2')
assert raw('validation-final1')==raw('validation-final2')
assert raw(fresh)['Sparse index']!=raw('validation-final1')['Sparse index']
for name in arms:
    assert results[name]['reward']==0
    if name!='nop':
        assert len(raw(name))==5
        assert results[name]['families']['integrity_and_contract_surface']['passed']
        assert all(c['passed'] for c in results[name]['cases'] if c['name']=='all_fields_valid')
for name in arms[:2]:
    assert len(failed(name))==5
assert raw('standalone_bypass')==raw(dev)
tt=tomllib.loads((t/'task.toml').read_text())['verifier']['timeout_sec']
times=[results[run]['elapsed_sec'] for run in oracle_runs]
rss=max(results[run]['peak_rss_mib'] for run in oracle_runs)
headroom=[m for run in oracle_runs for v in margins(run).values() for m in v]
print('Headroom range',min(headroom),max(headroom),'runtime',tt/max(times),'RSS',rss)
assert min(headroom)>=15 and max(headroom)<=24
assert tt/max(times)>=4 and rss<2048
seed=int((d/'fresh_seed').read_text())
sparse=int((d/'sparse_seed').read_text())
lines=[f'The final sparse-index seed is {sparse}. The other validation regimes and probes use seed base {seed}. Each validation draw was generated after its applicable ceilings were frozen. The development draw reproduced its calibration values exactly. Both fresh passes reproduced all 30 metric values exactly. The runtime ratio uses the slowest final verifier time. It was {tt/max(times):.2f}× with peak RSS at most {rss:.1f} MiB.', '', '| Docker run | Reward | Checks passed | Seconds | Peak MiB | Accuracy ceilings missed |','|---|---:|---:|---:|---:|---:|']
for name,r in results.items():
    count=r['counts']
    assert name not in arms or not json.loads((d/'control-recheck.json').read_text())[name]['reward']
    losses=sum(x<0 for v in margins(name).values() for x in v) if raw(name) else 'aborted'
    lines.append(f"| {name} | {r['reward']} | {count['pass']}/{count['total']} | {r['elapsed_sec']:.2f} | {r['peak_rss_mib']:.1f} | {losses} |")
lines.extend(['', 'Headroom percentages below give development / fresh, using the same ceilings.','','| Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |','|---|---:|---:|---:|---:|---:|---:|'])
for r in limits:
    lines.append('| '+r+' | '+' | '.join(f'{v:.2f} / {w:.2f}' for v,w in zip(margins(dev)[r],margins(fresh)[r]))+' |')
lines.extend(['','Control losses below are ratios to the final ceilings. A value above one fails.','','| Control | Regime | Lineage | Active | Resting | Ambient | Discordant | Boundary |','|---|---|---:|---:|---:|---:|---:|---:|'])
for name in arms[:3]:
    for r in limits:
        lines.append('| '+name+' | '+r+' | '+' | '.join(f'{v/w:.3f}' for v,w in zip(raw(name)[r],limits[r]))+' |')
report=(d/'report.md.in').read_text().replace('RESULTS','\n'.join(lines))
(a/'A-REPORT.md').write_text(report)
status=json.loads((d/'prior/A-STATUS.json').read_text())
for key in ('r0_archived_reward','r0_winner_failed_regimes'):
    status.pop(key)
status.update(round=2,status='ready_for_b',regimes=4,fields_per_regime=192,wrong_controls_failed=5,strong_baseline_failed_regimes=4,r1_winner_failed_regimes=4,r1_archived_reward=1.0,oracle_rewards={k:results[k]['reward'] for k in oracle_runs},controls={k:results[k]['reward'] for k in arms},binding_headroom_pct=[round(min(headroom),3),round(max(headroom),3)],max_headroom_pct=round(max(headroom),3),runtime_headroom=round(tt/max(times),2),peak_rss_mib=rss,validation_seed=seed,sparse_validation_seed=sparse,evidence_dir='r2',ceilings=30)
status['real_system_mechanisms'][-2:]=['four-address split-panel packet registration with nonstationary lane and cycle errors','shared reagent lots and reciprocal, switching capture spectra','buffer-dependent index semantics with latent cartridge polarity']
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
