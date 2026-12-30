from pathlib import Path
import json,hashlib,glob
def read(name):
    p=Path(name)
    d=json.loads((p/'results.json').read_text())
    assert d['reward']==float((p/'reward.txt').read_text())
    return d
def check(name):
    d=read(name)
    assert d['reward']==1 and d['counts']['pass']==69
    assert d['elapsed_sec']<140 and d['peak_rss_kib']<3145728
    m=d['metrics']
    assert len(m['history'])==6 and all(z['epochs']==16 and z['peak']<=1e-6 for z in m['history'].values())
    return d
original=json.load(open(glob.glob('../../../synth/harbor-jobs/bme-sol-bme-229*nuc-r0*/*/verifier/results.json')[0]))
assert read('old')['metrics']==original['metrics'] and read('old')['reward']==1
controls='r0_winner strong_competent_baseline decoupled_or_static fixed_oracle standalone_bypass nop'.split()
runs='dev_a dev_b calibration_final val_a val_b'.split()
data={k:check(k) for k in runs}
for name in ['dev','val']:
    assert data[name+'_a']['metrics']==data[name+'_b']['metrics']
    def outcomes(d):
        return [dict(c,detail='') if c['name']=='peak_memory_under_3gib' else c for c in d['cases']]
    assert outcomes(data[name+'_a'])==outcomes(data[name+'_b'])
text=Path('report_header.md').read_text()
text+='''

## Final container matrix

| Run | Reward | Passed | Seconds | Peak MiB | Largest moment error |
|---|---:|---:|---:|---:|---:|
'''
for key in runs+controls:
    d=read(key)
    assert d['reward']==float(key in runs)
    f=d['counts']
    peak=max((x['peak'] for x in d['metrics'].get('history',{}).values()),default=0)
    rss=d['peak_rss_kib']
    text+=f"| {key} | {d['reward']} | {f['pass']}/{f['total']} | {d['elapsed_sec']} | {round(rss/1024,1) if rss else 'early stop'} | {format(peak,'.4g') if peak else '—'} |\n"
    if key in controls:
        assert d['metrics']['pooled_limits']==data['dev_a']['metrics']['pooled_limits']
        assert d['metrics']['worst_limits']==data['dev_a']['metrics']['worst_limits']
d=read('strong_competent_baseline')
peaks=[z['peak'] for z in d['metrics']['history'].values()]
failed=sum(p>1e-6 for p in peaks)
assert failed>=4 and all(z['epochs']==16 for z in d['metrics']['history'].values())
r0=read('r0_winner')
assert r0['families']['integrity_and_isolation']['fail']==0 and r0['families']['contract_schema_and_smoke']['fail']==0
def fails(d,pattern):
    return sum(not c['passed'] and pattern in c['name'] for c in d['cases'])
dur=max(d['elapsed_sec'] for d in data.values())
text+=f"""
Independent reruns have identical metrics and check outcomes on development and validation. Wall time and measured peak RSS varied. Slowest oracle wall time gives {560/dur:.2f}× against the internal worker budget and {600/dur:.2f}× against the external budget. Memory is a separate hard cap. Early returns skip later checks. Additional failures are logged per offending transition or mask row.

* r0_winner passed source and interface checks. It incurred {fails(r0,'_banks')} bank violations and {fails(r0,'_admission')} illegal transitions. It failed headwise conservation in {fails(r0,'moment_conservation')} regimes even before the first transition.
* strong_competent_baseline uses the rolling stale-aware support and exchange policy with full two-block objectives, all six axes and all conservation targets. Its strong-Wolfe L-BFGS runs up to 315 iterations over four penalty stages reaching 1e8. All 96 epochs replayed. Peak conservation errors were {', '.join(format(x,'.4g') for x in peaks)}. It failed {failed} of six regimes on conservation alone. It passed every fidelity limit.
* decoupled_or_static selects a legal initial support and refits the quadratic coefficients on that support each epoch. fixed_oracle also runs full nonlinear refinement and moment correction while keeping initial positions. The latter missed the two-bank mask rule {fails(read('fixed_oracle'),'masked_paths')} times despite passing the fidelity and conservation checks.
* standalone_bypass provides a separate library containing the rolling optimizer. Its external smoke passes, but the required method still raises NotImplementedError. nop leaves the workspace unchanged. Both fail at the compiler call.

## Fidelity margins

Each percentage is 100 × (1 − measured / limit), evaluated before rounding. Exact conservation, integer budgets, schema, repeatability and resource checks are hard invariants, separate from these continuous quality axes.

| Scope | Axis | Limit | Development | Calibration | Fresh validation |
|---|---|---:|---:|---:|---:|
"""
margins=[]
for scope in ('pooled','worst'):
    for axis,limit in data['dev_a']['metrics'][scope+'_limits'].items():
        text+=f'| {scope} | {axis} | {limit} |'
        for run in ('dev_a','calibration_final','val_a'):
            val=data[run]['metrics'][scope][axis]
            margin=100*(1-val/limit)
            assert 15<=margin<=24,(run,axis,scope,margin)
            margins.append(margin)
            text+=f' {val:.7f} ({margin:.2f}%) |'
        text+='\n'
text+='\nThe checked task manifest is r1/manifest.sha256. The public-only hash list is in PUBLIC-HANDOFF.md. See the generator offsets and run details in A-STATUS.json.\n'
Path('../A-REPORT.md').write_text(text)
p=Path('../A-STATUS.json')
d=json.loads(p.read_text())
d.update(status='ready_for_b',round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed,real_system_mechanisms=['six-base tokenization and interval overlap','banked shared support with irreversible eviction and limited admissions','mask-dependent reuse of block-two key/value inputs','per-head mass and group embedding conservation','masked vocabulary readout and temporal drift'],oracle={k:data[k]['reward'] for k in runs},controls={k:read(k)['reward'] for k in controls},seed_offsets={'dev':1937000,'calibration':6279000,'validation':73840100},headroom_percent=[min(margins),max(margins)],slowest_sec=dur,worker_runtime_factor=560/dur,deterministic=True,manifest='r1/manifest.sha256')
p.write_text(json.dumps(d,indent=2)+'\n')
