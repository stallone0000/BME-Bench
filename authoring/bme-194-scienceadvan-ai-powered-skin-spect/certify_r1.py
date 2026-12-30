"""Verify the archived replay and final Docker evidence before writing status."""
from margins import a, read, gates
import json,hashlib,re

t=a.parents[1]/'tasks'/a.name
for row in (a/'frozen-r1.sha256').read_text().splitlines():
    sha,name = row.split('  ')
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==sha
history = a.parents[1]/'synth/harbor-jobs/bme-sol-bme-194-scienceadvan-ai--r0-a1-1798618914'
old=json.loads(next(history.glob('*/verifier/results.json')).read_text())
replay = read('replay_original')
assert replay['reward']==old['reward']==1.0
def differences(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        return max(differences(x[k],y[k]) for k in x)
    return abs(x-y)
err = differences(replay['metrics'],old['metrics'])
assert err < 1e-12
print('archived vs recovered',err)

contract = (t/'environment/CONTRACT.md').read_text()
limits = {name.lower():[float(x),float(y)] for name,x,y in re.findall(
    r'^\| (\w+) \| ([0-9.]+) \| ([0-9.]+) \|$', contract, re.M)}
assert len(limits)==6
def case(r,name):
    return next(c for c in r['cases'] if c['name']==name)
def failed(r):
    return [g for g,v in r['families'].items() if g.startswith('R') and v['fail']]
controls = {'r0_winner':'final-r0', **{c:'final-'+c for c in
        ['strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']}}
wrong={key:read(path) for key,path in controls.items()}
for name,r in wrong.items():
    assert r and r['reward']==0 and 'verifier_crash' not in r['families'],name
    if name in ('standalone_bypass','nop'):
        assert r['families']['integrity_and_anti_bypass']['fail']==2
        continue
    assert r['counts']['total']==52 and case(r,'driver_exit_ok')['passed']
    assert r['families']['integrity_and_anti_bypass']['fail']==0
    assert r['families']['output_validity_and_bounds']['fail']==0
    assert r['families']['pooled_slas']['fail']>0
    if name!='r0_winner':
        assert case(r,'closed_exchange')['passed']
        assert case(r,'reversed_renamed_reproducibility')['passed']
    print(name, r['counts'],failed(r))
assert len(failed(wrong['strong_competent_baseline']))>=4

runs = {key:read(key) for key in ('final-dev','final-fresh','repeat-dev','repeat-fresh')}
headroom=[]
times=[]
for name,r in runs.items():
    assert r and r['reward']==1 and r['counts']['pass']==52, name
    assert case(r,'reversed_renamed_reproducibility')['detail']=='max_abs_diff=0.000e+00'
    assert r['metrics']==runs[name.replace('repeat','final')]['metrics']
    driver = case(r,'driver_exit_ok')['elapsed_sec']
    probe = case(r,'reversed_renamed_reproducibility')['elapsed_sec']
    times.extend([600/r['wall'],420/driver,90/probe])
    for c in r['cases']:
        if c['name'] in limits:
            assert c['limit']==limits[c['name']][int(c['family']!='pooled_slas')]
    for kind,m,group,x,lim,pct in gates(r):
        assert 15<=pct<=24,(name,kind,m,pct)
        headroom.append(pct)
    print(name,r['wall'],driver,probe)
assert min(times)>=4
print('all margins',min(headroom),max(headroom),'worst speed ratio',min(times))
seed=int((a/'validation-seed').read_text())
report=(a/'r1-report-head.md').read_text()
report+=f"""
## Protocol and replay evidence

All logs below are under logs/r1/. The original trial replay scored 86/86 on the archived verifier. The largest absolute difference over every pooled and per-regime score versus the winning Harbor results was {err:.3g}. The unchanged reconstruction.py SHA-256 is c2c6d260dcf18f7562c09cde56e8ff94497e51c41b786787480ad6426dd72218. See replay_original/ and final-r0/. Even with balance and repeat-probe gates ignored, the old solver fails the new numerical limits.

The initial pilots used interim limits and smaller sets. Calibration used master seeds 810703 and 8135467. The task files and ceilings were frozen in frozen-r1.sha256 before drawing the additional validation master seed {seed}. Each full suite uses master + 100 × zero-based regime index + pair index. The fresh run changes only BASE_SEED in a private temporary copy. All anatomy, faults, spectra, motion and noise are regenerated. The repeats run in separate containers. Every full-precision pooled and per-regime score reproduced exactly. The reversed and renamed two-pair probe gave zero maximum absolute difference in all four runs.

The Docker build used bmebench-a-{a.name}:r1 from environment/ on linux/arm64. The runner run.sh uses disposable offline containers with two CPUs, four thread environment limits of 2, 4 GiB container memory and a separate 3 GiB driver RSS limit. Wall times include startup, installation, the verifier and teardown to the nearest second. The raw JSON carries the driver, repeat-probe and Python verifier times. The smallest timeout-to-runtime ratio over full runs, main drivers and repeat probes was {min(times):.2f}×.

| Docker log | Passed | Reward | Wall s | Driver s | Peak MiB | Failed regimes | Pooled misses |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
for name,r in list(runs.items())+[(controls[k],v) for k,v in wrong.items()]:
    counts=r['counts']
    driver=rss=n=pool='—'
    if counts['total']==52:
        driver=f"{case(r,'driver_exit_ok')['elapsed_sec']:.2f}"
        rss=f"{case(r,'memory_budget_3gib')['peak_rss_bytes']/2**20:.1f}"
        n=len(failed(r))
        pool=r['families']['pooled_slas']['fail']
    report+=f"| {name} | {counts['pass']}/{counts['total']} | {r['reward']} | {r['wall']} | {driver} | {rss} | {n} | {pool} |\n"
report+="""
## Binding ceilings

Headroom is 100 × (1 − score / limit). The local column uses the maximum regime mean for each metric. Every regime must independently pass the same ceiling. The table reports rounded values. The verifier uses the unrounded data.

| Gate | Limit | Development | Margin | Fresh | Margin |
|---|---:|---:|---:|---:|---:|
"""
for l,r in zip(gates(runs['final-dev']),gates(runs['final-fresh'])):
    report+=f"| {l[0]} {l[1]} | {l[4]:.5f} | {l[3]:.8f} {l[2][:3] if l[0]=='worst' else ''} | {l[5]:.2f}% | {r[3]:.8f} {r[2][:3] if r[0]=='worst' else ''} | {r[5]:.2f}% |\n"
report+="""
## Numerical discrimination

The strong baseline met all non-accuracy gates and five of six pooled targets. Its specimen illumination errors exceeded the local gain ceiling in every regime. The static fit cannot reproduce the endpoint change. For the archived winner the main balance gate and the probe's balance check both reject its independently reconstructed maps. The six pooled scores and all regime scores are still computed from the main output.

| Run and regime | Gain | Spectrum | Oxygen | Exchange | Detail | Response |
|---|---:|---:|---:|---:|---:|---:|
"""
for name,r in [('Dev',runs['final-dev']),('Fresh',runs['final-fresh'])]+list(wrong.items()):
    if not r['metrics']['pooled']:continue
    for group,metrics in [*r['metrics']['regimes'].items(),('pooled',r['metrics']['pooled'])]:
        report+=f"| {name} {group} | "+' | '.join(f'{metrics[m]:.7f}' for m in limits)+' |\n'
report+="""
## Handoff

audit.py checks the entire task including model bytes and generates the twelve-file public manifest. The institutional MIT notice and upstream API identifiers remain intact. No study title, author names, paper IDs, checkout URLs, usernames or host paths were found. The public smoke contains no hidden distributions. certify_r1.py checks hashes, control outcomes, archived numerical reproduction, published ceilings, accuracy margins, repeat agreement and timeout ratios. The verification evidence is from local Docker runs. No new frontier solver evaluation or Role B approval is claimed.
"""
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'round0/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=len(wrong),
              strong_baseline_failed_regimes=len(failed(wrong['strong_competent_baseline'])),
              real_system_mechanisms=['paired hyperspectral decoding and shared pickoff calibration',
                    'line motion, chromatic mixing and stateful charge retention',
                    'oxygen exchange with pointwise haemoglobin conservation',
                    'masked normalized spectral response through the frozen encoder'],
              r0_winner_reward=0.0, r0_replay_reward=1.0,regimes=6,pairs=72,
              oracle_rewards={k:r['reward'] for k,r in runs.items()},
              oracle_headroom_percent=[round(min(headroom),3),round(max(headroom),3)],
              minimum_runtime_margin=round(min(times),3),validation_seed=seed,
              evidence='logs/r1/',report='A-REPORT.md')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
