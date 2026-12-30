from pathlib import Path
import hashlib, json,subprocess,ast
here=Path(__file__).resolve().parent
a=here.parent
t=a.parents[1]/'tasks'/a.name
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=here/'freeze.sha256'
subprocess.run(['sha256sum','--quiet','-c',str(manifest)],cwd=t,check=True)
assert len(manifest.read_text().splitlines())==len([f for f in t.rglob('*') if f.is_file()])
valid=int(Path("validation/seed").read_text())
for p in (t/'tests').rglob('*'):
    if p.is_file():
        v=Path('validation/tests')/p.relative_to(t/'tests')
        assert p.read_text().replace('8159237',str(valid))==v.read_text()
controls='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
jobs='dev dev2 unseen unseen2 dev_solo unseen_solo'.split()
solo=['dev_solo','unseen_solo']
allruns={k:json.loads((Path(k)/'results.json').read_text()) for k in jobs+controls}
for k,d in allruns.items():
    assert d['reward']==float(k in jobs)==float((Path(k)/'reward.txt').read_text())
    if k=='standalone_bypass':
        assert 'CALLER_OVERRIDED_FIND_BARCODE_UMI' in d['fatal_error']
    else:
        assert d['fatal_error'] is None and d['counts']['total']==109 and d['families']['structural']['pass']==8
    if k in jobs:
        assert d['counts']['pass']==109
        if k in solo: assert d['runtime_sec']<=145
        assert all(15<=r['headroom_pct']<=24 for r in d['cases'] if 'headroom_pct' in r)
for k in ['dev','unseen']:
    for field in ['cases','metrics','commitment_sha256']:
        assert allruns[k][field]==allruns[k+'2'][field]==allruns[k+'_solo'][field]
def failed(d):
    return [x.removeprefix('sla_') for x,f in d['families'].items() if x.startswith('sla_') and f['fail'] and x!='sla_pooled']
for k in controls[:2]:
    assert len(failed(allruns[k]))>=4
assert allruns['dev']['metrics']==json.loads(Path('calibration-metrics.json').read_text())[0]
assert allruns['dev']['commitment_sha256']==json.loads(Path('expanded/dev/results.json').read_text())['commitment_sha256']
assert allruns['dev']['commitment_sha256']!=allruns['unseen']['commitment_sha256']
assert Path('sim-scan.log').read_text().count("'recombinants'")==8
labels={'spatial':'Spatial','family':'Family','phantom':'Phantom','lost_rep':'Lost rep','escape':'Escape'}
def limits(d):
    return [c for c in d['cases'] if 'headroom_pct' in c]
def bounds(d):
    a=[case['headroom_pct'] for case in limits(d)]
    return [min(a),max(a)]
def margins(d):
    return '–'.join('%.2f'%v for v in bounds(d))+'%'
text=Path('methods.md').read_text()
text+=f"""
## Release evidence

Development base 8159237 and fresh base {valid} differ by a single seed substitution. Each suite contains 76 independent scored streams and 60,800 authentic originals. All three executions per suite reproduced every case and all scored batch commitments exactly. timing.sh waits for the other task containers to finish before measuring validation and development serially. Against the 580-second inner deadline these two runs give {580/max(allruns[k]['runtime_sec'] for k in solo):.2f}× or more runtime headroom. The host remains shared. During overlapping runs, the slowest reference time was {max(allruns[k]['runtime_sec'] for k in jobs):.3f} seconds, corresponding to {580/max(allruns[k]['runtime_sec'] for k in jobs):.2f}× against the inner deadline and {600/max(allruns[k]['runtime_sec'] for k in jobs):.2f}× against the outer deadline. Both the serial and concurrent timings are retained. Headroom on each continuous limit is 100 × (limit − loss) / limit. The control failures are measured on development panels.

| Docker run | Reward | Passed | Seconds | Peak worker MiB | Margin range or failed regimes |
|---|---:|---:|---:|---:|---|
"""
for k,d in allruns.items():
    if k in jobs:
        note=margins(d)
    elif k=='standalone_bypass':
        note='fixed dispatch override'
    else:
        note=', '.join(failed(d))+f" ({sum(not c['passed'] for c in limits(d))}/25 loss checks failed)"
    text+=f"| {k} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {d['runtime_sec']:.3f} | {d['peak_rss_mb']} | {note} |\n"
text+="""
### Pooled losses

| Run | Spatial | Family | Phantom | Lost rep | Escape |
|---|---:|---:|---:|---:|---:|
"""
for k in ['dev','unseen',*controls]:
    if k=='standalone_bypass': continue
    d=allruns[k]
    text+='| '+k+' | '+' | '.join(f"{d['metrics']['pooled'][m]:.6f}" for m in labels)+' |\n'
text+="""
The archived winner earned 1.0 on all 79 prior checks. On the new task it completed the same fixed interface and all 76 panel checks. Its rejection behavior is measured on the recombinant denominator even for a perfectly recovered donor. The upgraded control also completed every panel and failed each of the four regimes. Neither result depends on a timeout or missing input field.

### All reference limits

| Scope | Loss | Ceiling | Development | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for x,y in zip(limits(allruns['dev']),limits(allruns['unseen'])):
    assert x['name']==y['name'] and x['limit']==y['limit']
    scope,m=x['name'].removeprefix('limit_').split('_',1)
    text+=f"| {scope} | {labels[m]} | {x['limit']:.6f} | {x['value']:.6f} | {x['headroom_pct']:.2f}% | {y['value']:.6f} | {y['headroom_pct']:.2f}% |\n"
text+="""
### Reproduction

Run scripts from the private r2 directory. Use build.sh, then run.sh with the control name or oracle and a new output directory name. A third argument of "$PWD/validation/tests" selects the validation suite. Every output directory contains the log, reward and case-level results. scan.sh audits both generated suites. replay_check.py verifies the historical reconstruction. report.py checks the manifests, validation delta, repeatability, margins and controls. Do not use calibration scripts for verification, as they rewrite task limits.

"""
text+='The complete task manifest is r2/freeze.sha256. Its SHA-256 is `'+digest(manifest)+'`.\n'
for k in ['dev','unseen']:
    text+=f"\nThe {k} commitment digest is `{allruns[k]['commitment_sha256']}`.\n"
(a/'A-REPORT.md').write_text(text)
s=json.loads((a/'r1-archive/A-STATUS.json').read_text())
s.update(status='ready_for_b',round=2,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=4,
    controls={k:allruns[k]['reward'] for k in controls},validation_seed=valid,dev_seed=8159237,
    oracle={k:dict(reward=allruns[k]['reward'],runtime_sec=allruns[k]['runtime_sec'],margin_range_pct=bounds(allruns[k]),commitment_sha256=allruns[k]['commitment_sha256']) for k in jobs},
    runtime_margin=round(580/max(allruns[k]['runtime_sec'] for k in solo),3),
    runtime_basis="580s divided by slower of serial development and validation runs",
    all_runs_min_runtime_margin=round(580/max(allruns[k]['runtime_sec'] for k in jobs),3),
    outer_timeout_all_runs_margin=round(600/max(allruns[k]['runtime_sec'] for k in jobs),3),
    manifest_sha256=digest(manifest),scored_panels=76,regimes=4,checks=109,quantitative_limits=25)
s['real_system_mechanisms']+=['latent terminal fragment size selection by gene','recombinant cassette rejection under changing burden']
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
print('All evidence checks passed')
