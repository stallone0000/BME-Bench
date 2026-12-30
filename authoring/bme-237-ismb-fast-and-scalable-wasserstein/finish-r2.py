from stats import *
import hashlib,math
report=Path('report-r2.md').read_text()
data={n:read(n) for n in names}
limits=json.loads((logs/'limits.json').read_text())
status=json.loads(Path('round1/A-STATUS.json').read_text())
status.update(round=2,status='ready_for_b',controls={},wrong_controls_failed=5,oracle_runs={})
status['real_system_mechanisms']+=['latent lane resets and phenotype-dependent selection','matched untreated aliquots with limited event counts','paired one-sided conversion errors and temporal flux']
assert 'all audit checks passed' in (logs/'audit.log').read_text()
assert (logs/'smoke.log').read_text().count('interface OK')==2
assert read('archive')['reward']==1
report+='''
## Final Docker receipts

The following times include the scored stream and the entire verifier respectively. The latter includes construction, determinism and permutation probes. Peak RSS is for the scored runner.

|Run|Root seed|Pass / 41|Reward|Stream s|Verifier s|Peak MiB|Regimes failed|Pool axes failed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
'''
allm=[]
for name,d in data.items():
    assert d['counts']['total']==41 and len(d['summary_metrics'])==5
    assert all(c['passed'] for c in d['cases'][:11])
    assert d['reward']==float(name in seeds)
    reg=sum(f['fail']>0 for k,f in d['families'].items() if k.startswith('regime_'))
    pool=d['families']['pooled_sla']['fail']
    if name not in seeds:
        assert reg==4 and pool
        if name=='strong_competent_baseline':
            status.update(strong_baseline_failed_regimes=reg,strong_baseline_failed_pooled_axes=pool)
    else: allm.extend(margins(d))
    status['oracle_runs' if name in seeds else 'controls'][name]=d['reward']
    report+=f"|{name}|{seeds.get(name,seeds['dev1'])}|{d['counts']['pass']}|{d['reward']}|{d['runtime']['stream_wall_sec']:.3f}|{elapsed(name):.3f}|{d['runtime']['runner_peak_rss_mib']:.2f}|{reg}|{pool}|\n"
    for key,row in d['summary_metrics'].items():
        assert [v['limit'] for v in row.values()]==limits[key]
for i in (1,2):
    for key,row in read(f'work{i}')['summary_metrics'].items():
        assert [v['value'] for v in row.values()]==[v['value'] for v in data[f'dev{i}']['summary_metrics'][key].values()]
minvf=720/max(elapsed(n) for n in seeds)
minsf=600/max(data[n]['runtime']['stream_wall_sec'] for n in seeds)
print(minvf,minsf,min(allm),max(allm))
assert minvf>=4 and minsf>=4
assert min(allm)>=15 and max(allm)<=24
report+=f"""
Across all {len(allm)} final oracle measurements the smallest headroom was {min(allm):.3f}% and the largest was {max(allm):.3f}%. The lowest factors were {minvf:.2f}× against the overall verifier limit and {minsf:.2f}× against the scored stream limit. Both development replays reproduced all unrounded pilot measurements exactly. Both starter and oracle passed the public smoke. The numerical audit in logs-r2/audit.log also checked phantom truth, mass normalization, the marginal event law against a second implementation and likelihood derivatives by finite differences.

## Quantitative checks

Each cell gives the minimum and maximum percentage headroom across final oracle runs, followed by the strong baseline error as a multiple of the limit. Headroom is 100 × (1 − value / ceiling).

|Condition|Miss|Work|Local|Dose|Flux|Excess|
|---|---:|---:|---:|---:|---:|---:|
"""
for r,row in data['dev1']['summary_metrics'].items():
    report+='|'+r+'|'
    for m in row:
        hr=[data[n]['summary_metrics'][r][m]['headroom_pct'] for n in seeds]
        ratio=data['strong_competent_baseline']['summary_metrics'][r][m]['ratio']
        report+=f'{min(hr):.2f}–{max(hr):.2f}% / {ratio:.2f}×|'
    report+='\n'
report+='''
## Controls

* r1_winner uses the frozen reconstructed source. Its failures measure the acquisition shift with intact geometry, protocol and physical checks.
* strong_competent_baseline performs full five-parameter reference calibration at each interval and freezes those estimates during a regularized prefix refit of rank-dependent kinetics with the paired barcode, carry and dose likelihood. It uses more optimization iterations than the joint solution. It cannot resolve residual acquisition error using the treated counts.
* decoupled_or_static fits a single kinetic phenotype per gate while retaining joint instrument calibration.
* standalone_bypass supplies the complete solution under an alternate module and alternate driver. Both are ignored by the staging contract. Its graded behavior therefore matches nop.
* nop preserves the original zero-distance starter.

The table reports absolute pooled errors.

|Control|Miss|Work|Local|Dose|Flux|Excess|
|---|---:|---:|---:|---:|---:|---:|
'''
for n in status['controls']:
    report+='|'+n+'|'+''.join(f"{v['value']:.6f}|" for v in data[n]['summary_metrics']['Pool'].values())+'\n'
status.update(min_verifier_runtime_factor=round(minvf,3),min_stream_runtime_factor=round(minsf,3),min_margin_percent=round(min(allm),3),max_margin_percent=round(max(allm),3),seed_receipt='logs-r2/seeds.json',r1_archive_reward=1.,r1_exact_metrics_reproduced=54)
Path('A-REPORT.md').write_text(report)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
