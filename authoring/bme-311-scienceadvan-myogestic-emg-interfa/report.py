from results import *
import json
seed=json.loads(Path('seed_spec.json').read_text())
controls='nop standalone_bypass decoupled_or_static strong_competent_baseline'.split()
bad=[parse(x) for x in controls]
def digest(name):
    return re.search('trajectory (.*)',Path(name+'.log').read_text())[1]
names=['dev-1','dev-2','fresh-1','fresh-2']
oracle=[parse(n) for n in names]
for left,right in [(0,1),(2,3)]:
    assert oracle[left].groups==oracle[right].groups
    assert digest(names[left])==digest(names[right])
assert all(o.reward==1 and 4*o.seconds<=600 and o.seconds<=120 for o in oracle)
assert all(b.reward==0 for b in bad)
assert max(x.peak for x in oracle+bad)<=3*2**30
strong=bad[-1]
count=sum(len(fail(g,cap))>=2 for g in strong.groups)
assert count>=4 and len(fail(strong.pooled,pool))>=2
s=Path('architecture.md').read_text()
s+='\n## Measurements\n\nHost Docker with CPU quota 2, all four thread settings at 2, no network or GPU, memory and swap combined capped at 3 GiB. Each run used a fresh automatically removed container. Seconds are shell elapsed seconds for the complete test script. Memory is the container cgroup peak, including signal generation and verifier. Neither is a score axis.\n\n'
s+='| Suite | Reward | s | Peak MiB | Timeout factor | SHA-256 of all drive and pose samples |\n|---|---:|---:|---:|---:|---|\n'
for n,o in zip(names,oracle):
    s+=f'| {n} | {o.reward} | {o.seconds:g} | {o.peak/2**20:.2f} | {600/o.seconds:.2f}× | {digest(n)} |\n'
s+='\nHeadroom is 100 × (limit − measured) / limit. The regime row takes the largest RMSE separately for each axis. All entries use unrounded float64 comparisons in the verifier.\n\n'
s+='| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |\n|---|---|---:|---:|---:|---:|---:|\n'
for key,bounds in [('pooled',pool),('worst',cap)]:
    d=getattr(oracle[0],key)
    f=getattr(oracle[2],key)
    for row in zip(axes,bounds,d,head(d,bounds),f,head(f,bounds)):
        axis,z,x,h,y,k=row
        s+=f'| {key} | {axis} | {z} | {x:.8f} | {h:.2f}% | {y:.8f} | {k:.2f}% |\n'
m11=[sorted(g[4] for g in o.groups)[-2] for o in (oracle[0],oracle[2])]
h11=head(m11,[.02785]*2)
s+=f'| Second largest | motion | 0.02785 | {m11[0]:.8f} | {h11[0]:.2f}% | {m11[1]:.8f} | {h11[1]:.2f}% |\n'
s+='\nFor regime motion the binding headroom is the smaller of the two motion margins. This is the 11-of-12 condition on development and the hard maximum on the fresh suite. The separate nonbinding development maximum has 24.81% headroom.\n'
for o,z in zip([oracle[0],oracle[2]],h11):
    margins=head(o.pooled,pool)+head(o.worst,cap)
    margins[-1]=min(margins[-1],z)
    assert min(margins)>=15 and max(margins)<=24, margins
s+='\nAll four oracle runs completed every interface, protected-source and actuator check. Zero violations were allowed and zero occurred for shape, finiteness, drive range, aggregate load, change limit and servo consistency. These are discrete gates with no percentage margin.\n\n'
s+='## Mechanical controls\n\n'
s+='| Control | Reward | Hold | Open | Closing | Release | Motion | Failing pooled axes | Regimes failing ≥2 | Time (s) | Peak MiB |\n|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|\n'
for n,b in zip(controls,bad):
    vals=' | '.join(f'{x:.8f}' for x in b.pooled)
    s+=f'| {n} | {b.reward} | {vals} | {", ".join(fail(b.pooled,pool))} | {sum(len(fail(g,cap))>=2 for g in b.groups)} | {b.seconds:g} | {b.peak/2**20:.2f} |\n'
assert digest(controls[0])==digest(controls[1])
s+='\nAll controls passed schema and actuator checks. The starter and external decoder produced identical registered trajectory digests. The following breakdown counts only per-regime ceilings.\n\n'
s+='| Index | Dominant challenge | Strong baseline failures |\n|---|---|---|\n'
labels=['compound wear','two-row shift','fatigue','electronic noise','motion transients','multi-contact loss','involuntary recruitment','broad territories','rapid transitions','simultaneous drives','shift with contact faults','mixed recruitment and drift']
for i,(label,g) in enumerate(zip(labels,strong.groups)):
    s+=f'| {i} | {label} | {", ".join(fail(g,cap)) or "none"} |\n'
Path('A-REPORT.md').write_text(s)
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['16-bit bracelet decoding and stateful line suppression','circular 16 by 2 spatial filtering and sliding RMS','per-wearer proportional recruitment inference','contact and placement adaptation','causal rate-limited hand control'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
