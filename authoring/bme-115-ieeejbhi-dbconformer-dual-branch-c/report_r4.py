from pathlib import Path
import json
root=Path('results/r4')
runs=['dev1','dev2','blind1','blind2']
extra=['fresh1','fresh2','check1','check2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def read(n):return json.loads((root/('final_'+n)/'results.json').read_text())
strong=controls[-1]
data={n:read(n) for n in runs+controls}
for n in runs+controls:
 d=data[n]
 reward=float((root/('final_'+n)/'reward.txt').read_text())
 assert reward==float(n in runs)
 assert d['families']['resources']['passed'] and d['counts']['total']==77
for n in extra:
 data[n]=json.loads((root/('release_'+n)/'results.json').read_text())
 assert data[n]['counts']['pass']==77
for k in ['dev','fresh','check','blind']:
 a,b=data[k+'1'],data[k+'2']
 assert a['cases']==b['cases']
 assert all(v==b['families'][i] for i,v in a['families'].items() if i!='resources')
out=[Path('intro_r4.md').read_text()]
add=out.append
add('## Docker results\n')
add('| Run | Reward | Pass | Fail | Correct confident signs / eligible | Verifier s | Sampled peak bytes |')
add('|---|---:|---:|---:|---:|---:|---:|')
def seconds(n):return float((root/('final_'+n)/'seconds').read_text())
for n,d in data.items():
 if n in extra: continue
 c=d['counts']
 f=d['families']
 dec=[r['decision'] for i,v in f.items() if i not in ('pooled','resources') for r in v['windows'] if abs(r['clean'])>=3]
 add(f"| {n} | {int(c['fail']==0):.1f} | {c['pass']} | {c['fail']} | {sum(dec)} / {len(dec)} | {seconds(n):.3f} | {f['resources']['peak_bytes']} |")
worst=max(map(seconds,runs))
peak=max(data[n]['families']['resources']['peak_bytes'] for n in runs)
add(f"\nBoth final pairs and both intermediate pairs matched all case records and all 72 numerical window records exactly within each pair. Slowest oracle had {600/worst:.2f}× external and {540/worst:.2f}× internal time allowance. Peak oracle RSS clearance was {100*(1-peak/3/2**30):.2f}%. The sign rule is exact with no reversals or ties allowed at the confidence boundary. Integration and resource checks are binary.")
add('\nThe untouched workspace fails the edit check. The standalone decoder fails the Backbone check. The static projection removes witnesses and uses unit gains. The strong control is byte-identical to b-controls/r3/weighted. It uses analytic gradients, inverse variance weights, spectral regularization, four robust continuation stages of up to 150 bounded iterations each and full electronics carry.\n')
add('## Continuous comparisons\n')
add('Headroom is 100 × (1 − error / ceiling). Numbers below are rounded for display only.\n')
add('| Regime | Axis | Ceiling | Dev | % | 3141593 | % | 5813099 | % | Blind | % | Strong dev | Strong result |')
add('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|')
failed={}
summary={'dev':{},'fresh':{},'check':{},'blind':{}}
for a,b,c,d,s in zip(*(data[n]['cases'] for n in ('dev1','fresh1','check1','blind1',strong))):
 assert a['family']==b['family']==s['family'] and a['check']==b['check']==s['check']
 if 'value' not in a:
    assert s['pass']
    continue
 k=a['family']; axis=a['check']; lim=a['limit']
 assert lim==d['limit']==s['limit']
 if k!='pooled':assert lim==b['limit']==c['limit']
 x,y,u,q,z=[r['value'] for r in (a,b,c,d,s)]
 m,h,w,g=[100*(1-v/lim) for v in (x,y,u,q)]
 if not s['pass'] and k!='pooled':failed.setdefault(k,[]).append(axis)
 for t,v in zip(summary.values(),(m,h,w,g)):
    key=('pooled_' if k=='pooled' else 'worst_')+axis
    t[key]=min(v,t.get(key,100))
 add(f"| {k} | {axis} | {lim:g} | {x:.7g} | {m:.2f} | {y:.7g} | {h:.2f} | {u:.7g} | {w:.2f} | {q:.7g} | {g:.2f} | {z:.7g} | {'pass' if s['pass'] else 'fail'} |")
multi=sum(len(v)>=2 for v in failed.values())
assert multi>=4
add(f'\nThe weighted control failed at least one axis in {len(failed)} subjects, including {multi} with at least two failed axes. Per-subject limits guard tails. Pooled limits bind across the workload.')
print(summary,worst,peak,failed)
Path('A-REPORT.md').write_text('\n'.join(out)+'\n')
assert worst<=120 and all(v>=15 for t in summary.values() for v in t.values())
assert all(v<=24 for t in summary.values() for k,v in t.items() if k.startswith('pooled'))
status=json.loads(Path('development/r4/previous-status.json').read_text())
status['real_system_mechanisms'].append('sparse overlapping digitizer fault recovery with analog state estimation')
status.update(status='ready_for_b',round=4,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failed),strong_multi_axis_regimes=multi,oracle_runs=4,oracle_checks=77,evidence=str(root),peak_sampled_bytes=peak,slowest_oracle_verifier_seconds=worst,controls=dict.fromkeys(controls,0.),headroom_percent=summary)
status['minimum_headroom_percent']=min(v for t in summary.values() for v in t.values())
status['seed_bases']={'dev':837911,'blind':7129391,'fresh':3141593,'check':5813099}
status['rechecked_from_window_records']=['fresh','check']
status['evidence']='results/r4/final_*'
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
