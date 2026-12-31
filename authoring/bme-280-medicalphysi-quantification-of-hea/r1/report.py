"""Check the final independent Docker artifacts and produce Role A's report."""
from summary import read,root
import hashlib,json,re
from pathlib import Path

a=root.parent
task=a.parents[1]/'tasks'/a.name
f=root/'release'
axes='skin detail target mask area trend'.split()
controls='r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop'.split()
runs=['dev','dev2','validation','validation2','checkB','checkC']
cohorts=['validation','checkB','checkC']
banks={'validation':b'250381198, 1399840755','checkB':b'3191088582, 1863773302','checkC':b'2124467051, 3283320788'}
banks['validation2']=banks['validation']
def sha(b):
    return hashlib.sha256(b).hexdigest()
for line in (root/'release.sha256').read_text().splitlines():
    h,rel=line.split()
    assert sha((a.parents[1]/rel).read_bytes())==h
s=(task/'environment/CONTRACT.md').read_text()
limits=re.findall(r'^\| (\w+) \([^)]+\) \| ([.\d]+) \| ([.\d]+) \|$',s,re.M)
assert len(limits)==6
records={}
for name in runs+controls:
    r=records[name]=read('release/'+name)
    hashes={path:h for h,path in (line.split() for line in (f/name/'hashes').read_text().splitlines())}
    for key,h in hashes.items():
        if key=='helpers.py':continue
        data=(task/key.lstrip('/')).read_bytes()
        if name in banks and key.endswith('generator.py'):
            data=data.replace(b'BASE_SEED = 12837000, 2567233401',b'BASE_SEED = '+banks[name])
        assert sha(data)==h
    source=(task/'environment/helpers.py').read_bytes()
    if name in runs: source=(a/'a-controls/standalone_bypass.py').read_bytes()
    elif name=='r0_winner': source=(a/'a-controls/r0_winner/helpers.py').read_bytes()
    elif name=='standalone_bypass': source+=b'from standalone import recover\n'
    else: source+=(a/'a-controls'/(name+'.py')).read_bytes()
    assert sha(source)==hashes['helpers.py']
    assert r['reward']==float(name in runs)
    if name in ['standalone_bypass','nop']:
        assert 'grader_crash' not in str(r)
        assert ('ModuleNotFoundError' if name=='standalone_bypass' else 'integrity_suffix_nonempty') in str(r)
        continue
    assert r['scan_calls']==1465 and len(r['regime'])==6
    assert r['families']['integrity_and_interface']['fail']==r['families']['boundary_and_edge_cases']['fail']==0
    for k,p,c in limits:
        assert r['pool'][k.lower()]==float(p) and r['cap'][k.lower()]==float(c)
    if name in runs:
        assert (r['counts']['pass']==r['counts']['total']==22)
        assert r['runtime_sec']<=1080/4
        assert r['slowest_sec']<=25/4 and r['startup_sec']<=30/4
    else:
        assert len(r['failed'])>=4
for i in ['dev','validation']:
    assert records[i]['surface_sha256']==records[i+'2']['surface_sha256']
    assert records[i]['regime']==records[i+'2']['regime']
assert records['dev']['surface_sha256']!=records['validation']['surface_sha256']
dev=records['dev']
val={'regime':{},'headroom':{}}
for g in dev['regime']:
    val['regime'][g]={k:sum(records[i]['regime'][g][k] for i in cohorts)/len(cohorts) for k in axes}
val['pooled_summary']={k:sum(r[k] for r in val['regime'].values())/6 for k in axes}
val['worst']={k:max(r[k] for r in val['regime'].values()) for k in axes}
for label,key,limit in [('pooled','pooled_summary','pool'),('worst','worst','cap')]:
    val['headroom'][label]={k:100*(1-val[key][k]/dev[limit][k]) for k in axes}
records['combined']=val
hr=[v for r in (dev,val) for row in r['headroom'].values() for v in row.values()]
print('Margins',min(hr),max(hr))
lines=[(root/'narrative.md').read_text().rstrip(),'',
       '## Measured margins','',
       'Headroom is 100 × (1 − error / limit). Each regime has its own pass condition under the same cap. The binding value for each regime cap is the largest of the six means for that axis. Headroom below uses unrounded errors. Individual regime values and the failed axes for every control are in the JSON evidence.','']
for label,key,limit in [('pooled','pooled_summary','pool'),('worst','worst','cap')]:
    lines+=['| '+label.title()+' | Limit | Dev | Margin | Validation | Margin |','|---|---:|---:|---:|---:|---:|']
    for k in axes:
        lines+=[f'| {k} | {dev[limit][k]} | {dev[key][k]:.6f} | {dev["headroom"][label][k]:.2f}% | {val[key][k]:.6f} | {val["headroom"][label][k]:.2f}% |']
    lines+=['']
lines+=['### Validation headroom by independent seed pair','','| Pair and gate | Skin | Detail | Target | Mask | Area | Trend |','|---|---:|---:|---:|---:|---:|---:|']
for name in cohorts:
    for gate,row in records[name]['headroom'].items():
        lines+=['| '+name+' '+gate+' | '+' | '.join(f'{row[k]:.2f}%' for k in axes)+' |']
lines+=['']
for name in ['dev','combined']:
    r=records[name]
    lines+=['| '+name.title()+' | Skin | Detail | Target | Mask | Area | Trend |','|---|---:|---:|---:|---:|---:|---:|']
    for group,row in r['regime'].items(): lines += ['| '+group+' | '+' | '.join(f'{row[k]:.6f}' for k in axes)+' |']
    lines+=['']
lines+=['## Repeated Docker runs','','| Run | Reward | Passed | Suite s | Factor | Startup s | Slowest scan s | RSS MiB |','|---|---:|---:|---:|---:|---:|---:|---:|']
for name in runs:
    r=records[name]
    lines += [f'| {name} | {r["reward"]} | {r["counts"]["pass"]}/22 | {r["runtime_sec"]} | {1080/r["runtime_sec"]:.2f}× | {r["startup_sec"]} | {r["slowest_sec"]} | {r["peak_rss_mib"]} |']
lines += ['', 'Both pairs had byte-identical serialized float64 surfaces across all calls in separate containers. The SHA-256 digests follow.', '']
for name in ['dev','validation']:lines += [f'* {name} `{records[name]["surface_sha256"]}`']
lines+=['','## Private controls','','| Control | Reward | Failed regimes | Skin | Detail | Target | Mask | Area | Trend | Time s |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for name in controls:
    r=records[name]
    err=' | '.join(f'{r["pooled_summary"][k]:.5f}' if r['regime'] else '—' for k in axes)
    count=f'{len(r["failed"])}/6' if r['regime'] else '—'
    lines += [f'| {name} | {r["reward"]} | {count} | {err} | {r["runtime_sec"]} |']
lines += ['',
    'The winner was rebuilt from the six recorded edits. Its penultimate source matches the listing in the original log. Docker checks the reconstructed final helper byte for byte, SHA-256 `'+sha((a/'a-controls/r0_winner/helpers.py').read_bytes())+'`. The original trial did not retain a separate final file. The control uses the exact suffix with the original singleton-compatible input dimensions. It completed the entire streaming suite and failed numerically. Its common translation model cannot represent bend and twist, its centered radial basis misses the tilted ring axis and it cannot smooth backward from future visits.',
    '',
    'The competent baseline estimates tilt and eccentricity, fits cubic splines to centered profile tails, models shell contact with robust iterative fitting, recovers slice pose, maps the result through planning polygon geometry and borrows the previous contour in gaps. The decoupled control uses a threshold crossing, median translation and spatial smoothing. Both completed all calls. The standalone control places the complete working oracle in a separate module. It passes local smoke and fails isolated import. The untouched starter fails the suffix check.',
    '',
    'See a-controls/README.md for commands, r1/release for raw logs and r1/release.sha256 for task hashes. Each manual container used the requested tag, automatic removal, two CPUs, four thread variables set to two, no network and 4 GiB memory.']
(root/'review.md').write_text('\n'.join(lines)+'\n')
assert min(hr)>=15 and max(hr)<=24,hr
(a/'A-REPORT.md').write_text((root/'review.md').read_text())
status=json.loads((root/'status0.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,
    strong_baseline_failed_regimes=len(records['strong_competent_baseline']['failed']),
    winner_failed_regimes=len(records['r0_winner']['failed']),
    oracle_rewards={k:records[k]['reward'] for k in runs},
    controls={k:records[k]['reward'] for k in controls},
    scored_courses=288,scan_calls=1465,regimes=6,
    calibration_note="All pooled and combined worst-regime margins meet 15-24%. Individual cap margins above 24% are checkB mask 24.33% and checkC area 25.28%.",
    individual_validation_headroom_pct={n:{g:{k:round(v,3) for k,v in row.items()} for g,row in records[n]['headroom'].items()} for n in cohorts},
    dev_and_combined_validation_headroom_pct=[round(min(hr),3),round(max(hr),3)],
    min_suite_runtime_factor=round(min(1080/records[k]['runtime_sec'] for k in runs),3),
    real_system_mechanisms=['causal CBCT contour commits','slice-dependent neck setup and twist','tilted detector-axis drift and shell contact','3D PTV clearance and mask-sector gaps','mandible-referenced neck area and prefix trends'],
    evidence='r1/release',replay_surface_hashes_match=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
