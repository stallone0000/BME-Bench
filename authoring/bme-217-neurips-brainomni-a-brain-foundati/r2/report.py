import json, re, hashlib, subprocess
from pathlib import Path
r = Path(__file__).resolve().parent
a = r.parent
t = a.parent.parent/'tasks'/a.name
c = a/'a-controls'
subprocess.run(['sha256sum','-c',r/'freeze.sha256'],cwd=t,check=True)
public = (a/'PUBLIC-HANDOFF.md').read_text().split('```')[1].strip().splitlines()
assert len(public)==11
for line in public:
    h,name = line.split()
    assert hashlib.sha256((t/name).read_bytes()).hexdigest()==h
for file in [t/'instruction.md',t/'task.toml',*(t/'environment').iterdir(),*(t/'tests').iterdir()]:
    assert file.is_file() and not file.is_symlink()
    assert not re.search(r'github|https?://|spark-7873|shiqilong|hongyisen|neurips|brainomni|/data/shared|hf-mirror|modelscope|arxiv|bme-217|doi.org',file.read_text(),re.I)
seed=int((r/'validation-seed.txt').read_text())
for p in (t/'tests').iterdir():
    s=p.read_text()
    assert (r/'detail'/p.name).read_text()==s.replace('[:300]','[-300:]')
    assert (r/'fresh'/p.name).read_text()==s.replace('7321702',str(seed)).replace('7321799',str(seed+97))
    assert (r/'complete'/p.name).read_text()==s.replace('if len(completed_regime_means) < len(scored_suite):','if False:  # Diagnostic run, always score all four groups.')
runs=['dev1','dev2','fresh1','fresh2']
controls='r1_winner strong_competent_baseline decoupled_or_static standalone_bypass nop full_stream_only'.split()
allruns = {n:json.loads((r/(n+'.json')).read_text()) for n in runs+controls+['strong_all']}
def hashes(d):
    return {i['name']:i['details']['sha256'] for i in d['cases'] if 'sha256' in i['details']}
def means(d):
    return [v['means'] for v in d['regimes'].values() if v['means']]
def pooled(d):
    return {k:sum(m[k] for m in means(d))/4 for k in d['pooled']}
def metrics(d):
    return set(k for k,v in d['pooled'].items() if pooled(d)[k]>v['limit'])
for first,second in [('dev1','dev2'),('fresh1','fresh2')]:
    d,e = allruns[first],allruns[second]
    assert hashes(d)==hashes(e) and len(hashes(d))==64
    assert d['pooled']==e['pooled'] and d['regimes']==e['regimes']
assert not set(hashes(allruns['dev1']).values())&set(hashes(allruns['fresh1']).values())
for n,d in allruns.items():
    assert d['reward']==float(n in runs)
    assert d['families']['integrity']['pass']==1
    if n=='standalone_bypass':
        diagnostic=json.loads((r/'detail_trace.json').read_text())
        assert diagnostic['reward']==0.0 and diagnostic['counts']==d['counts']
        assert "No module named 'standalone'" in diagnostic['cases'][1]['details']['errors'][0]
        assert 'worker_error:error' in str(d['cases'][1])
        assert (r/'detail_trace.log').read_text()==(r/'standalone_bypass.log').read_text()
        continue
    assert all(i['passed'] or i['family'] in ('regime_slas','pooled_slas') for i in d['cases'])
    if len(means(d))<4: assert metrics(d), n
    else:
        assert all(abs(pooled(d)[k]-v['value'])<1e-13 for k,v in d['pooled'].items())
    if n in runs: assert d['counts']==dict(total=80,**{'pass':80},fail=0)
for n in controls:
    assert (c/n/'result.json').read_bytes()==(r/(n+'.json')).read_bytes()
assert 'rms_recovery' in metrics(allruns['r1_winner'])
for line in (c/'r1_winner/source.log').read_text().splitlines()[-2:]:
    assert line.split() in [row.split() for row in (r/'r1_winner.log').read_text().splitlines()]
assert 'All five match' in (r/'witness.log').read_text()
assert 'All 25' in (r/'checks.log').read_text()
full = allruns['strong_all']
assert len(means(full))==4 and all(not g['passed'] for g in full['regimes'].values())
strong=allruns['strong_competent_baseline']
assert hashes(strong).items()<=hashes(full).items()
assert means(strong)==means(full)[:len(means(strong))]
out=[(r/'narrative.md').read_text().rstrip(),'','## Release results','',
     f'The post-freeze validation seed is {seed}. Its boundary seed is {seed+97}. For each split both runs produced identical SHA-256 hashes over Z and words for all 64 scored recordings. Pooled and regime means agree exactly. Each run also repeats a recording after the batch and in a new process.','',
     '| Oracle | Reward | Checks | Verifier s | Peak call s | Peak RSS MiB | Suite margin | Call margin |',
     '|---|---:|---:|---:|---:|---:|---:|---:|']
ratios=[]
for n in runs:
    d=allruns[n]['runtime']
    wall,peak,mem=d['total_elapsed_sec'],d['max_call_sec'],d['max_rss_mib']
    ratios.extend((600/wall,30/peak))
    out.append(f'| {n} | 1.0 | 80/80 | {wall} | {peak} | {mem} | {600/wall:.2f}× | {30/peak:.2f}× |')
assert min(ratios)>=4
out+=['','Each cell below gives the measured error and headroom as 100 × (1 − error / limit). Binding comparisons include every pooled limit and the smallest regime headroom on each axis for each split.','',
      '| Split and group | Stacked RMS | Field MAE | Spectrum MAE | Archive differential | Monitor differential |','|---|---:|---:|---:|---:|---:|']
binding=[]
margins=[]
for n in ['dev1','fresh1']:
    d=allruns[n]
    keys=list(d['pooled'])
    table={'pooled':dict(means=pooled(d),limits={k:v['limit'] for k,v in d['pooled'].items()}),**d['regimes']}
    rows=[]
    for group,v in table.items():
        row=[100*(1-v['means'][k]/v['limits'][k]) for k in keys]
        margins.extend(row)
        rows.append(row)
        out.append('| '+n+' '+group+' | '+' | '.join(f"{v['means'][k]:.6f} ({x:.2f}%)" for k,x in zip(keys,row))+' |')
    binding+=rows[0]+list(map(min,zip(*rows[1:])))
assert min(margins)>=15 and max(margins)<=28 and max(binding)<=24
out+=['',f'Binding headroom spans {min(binding):.3f}% to {max(binding):.3f}%. The largest individual headroom is {max(margins):.3f}%.','',
      '| Control | Reward | Failed / completed groups | Stacked RMS | Field | Spectrum | Archive | Monitor | Seconds |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for n in controls+['strong_all']:
    d=allruns[n]
    count=len(means(d))
    failures=sum(not g['passed'] for g in d['regimes'].values() if g['means'])
    cells=['—']*5 if not count else [('≥' if count<4 else '')+f'{v:.6f}' for v in pooled(d).values()]
    out.append(f"| {n} | 0.0 | {failures}/{count} | "+' | '.join(cells)+f" | {d['runtime']['total_elapsed_sec']} |")
out+=['','The ≥ entries are lower bounds from complete groups with zero assumed for every unmeasured group. A dash indicates that the standalone helper failed staging. The strong_all row is an expanded evaluation of the same implementation.','',
      '| Strong control | Stacked RMS | Field | Spectrum | Archive | Monitor |','|---|---:|---:|---:|---:|---:|']
for name,v in full['regimes'].items():
    out.append('| '+name+' | '+' | '.join(f"{v['means'][k]:.6f}" for k in keys)+' |')
out+=['','The public handoff contains digests of the 11 public files. The frozen manifest covers those plus the solution and verifier. No host identifier, private path, individual username, paper identifier, repository link or mirror URL matched the release audit. The original institutional rights notices remain in LICENSE.','']
(a/'A-REPORT.md').write_text('\n'.join(out))
old=json.loads((r/'previous/A-STATUS.json').read_text())
status={k:old[k] for k in ['task_id','subdomain','stack','gpu_required','repo_url','commit_sha']}
status={'status':'ready_for_b','round':2,**status,
    'real_system_mechanisms':['Moving magnetic field calibration with delayed response','Switched path gains, artifact monitor loading, contact and motion inference','Four-stage RVQ with two receivers and one byte budget','Nominal and differential waveform and spectral fidelity'],
    'wrong_controls_failed':len(controls),'strong_baseline_failed_regimes':4,
    'oracle_min_runtime_ratio':round(min(ratios),3),'oracle_runs':4,'scored_recordings_per_run':64,
    'rewards':{k:v['reward'] for k,v in allruns.items()},
    'binding_headroom_pct':[round(min(binding),3),round(max(binding),3)],
    'largest_nonbinding_pct':round(max(margins),3),'deterministic_scored_outputs':128,
    'validation_seed':seed,'evidence':'r2','verification':'Docker linux/arm64'}
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
