"""Verify receipts and regenerate the private tables, with no dependency on tests/."""
from pathlib import Path
import hashlib,json,math,sys
r=Path(__file__).resolve().parent
a=r.parent
t=r.parents[2]/'tasks'/a.name
for line in (r/'freeze.sha256').read_text().splitlines():
    expected,filename=line.split()
    assert hashlib.sha256((t/filename).read_bytes()).hexdigest()==expected, filename
limits=json.loads((r/'limits.json').read_text())
for line in (r/"controls.sha256").read_text().splitlines():
    h,relative=line.split()
    assert hashlib.sha256((a/relative).read_bytes()).hexdigest()==h
table=(t/'environment/CONTRACT.md').read_text().split('| Scope |')[-1].splitlines()[2:]
for line,(name,values) in zip(table,limits.items(),strict=True):
    scope,*cells=[v.strip() for v in line.strip('|').split('|')]
    assert scope.lower()==name and list(map(float,cells))==values
axes=['inheritance','crossover','event','call_error','rate']

def read(name):
    lines=(r/'logs'/f'{name}.log').read_text().splitlines()
    data=json.loads(next(l for l in lines if l.startswith('{')))
    data['reward']=float(next(l for l in lines if l.startswith('reward ')).split()[1])
    data['container']=int(next(l for l in lines if l.startswith('peak_bytes ')).split()[1])
    return data

def verify(name):
    d=read(name)
    n=len(d['cases'])-5
    assert n==720 and d['counts']['total']==725
    assert d['reward']==float(d['counts']['pass']==725)
    if name in ['nop','standalone_bypass']:
        assert 'error' in d and d['reward']==0
        return d
    assert 'error' not in d and all(row['passed'] for row in d['cases'][:n])
    margins=[]
    for g,lim in limits.items():
        scores=d['families'][g]['scores']
        rows=[c['totals'] for c in d['cases'][:n] if g=='pooled' or c['name'].startswith(g+'/')]
        assert len(rows)==(720 if g=='pooled' else 180)
        for j,axis in enumerate(axes):
            x=sum(row[j][0] for row in rows)/sum(row[j][1] for row in rows)
            if j in (0,1,4):
                x=math.sqrt(x)
            score=scores[axis]
            assert math.isclose(x,score['loss'],rel_tol=1.e-13) and score['limit']==lim[j]
            assert score['passed']==(x<=lim[j])
            margins.append(100*(1-x/lim[j]))
        assert d['families'][g]['passed']==all(v['passed'] for v in scores.values())
    d['margins']=margins
    print(name,d['reward'],round(d['elapsed'],3),min(margins),max(margins))
    for i,v in enumerate(margins):
        if not 15<=v<=24 and d['reward']==1: print('outside',list(limits)[i//5],axes[i%5],v)
    return d
if len(sys.argv)>1:
    for name in sys.argv[1:]:
        verify(name)
    sys.exit()

oracle=['dev1','dev2','fresh1','fresh2']
negative=['r0_winner','strong','decoupled_or_static','local_confirmation','standalone_bypass','nop']
runs={name:verify(name) for name in oracle+negative}
for x,y in [('dev1','dev2'),('fresh1','fresh2')]:
    for k in ['cases','families','counts','margins']:
        assert runs[x][k]==runs[y][k]
assert runs['dev1']['cases']!=runs['fresh1']['cases']
for name in oracle:
    d=runs[name]
    assert d['reward']==1 and d['elapsed']<=145
    assert min(d['margins'])>=15 and max(d['margins'])<=24
for name in negative:
    d=runs[name]
    assert d['reward']==0
    if name in negative[:4]:
        assert all(not val['passed'] for val in d['families'].values())
margins=[m for name in oracle for m in runs[name]['margins']]
worst=max(runs[name]['elapsed'] for name in oracle)
out=['## Docker results','',
     '|Run|Reward|Passed checks / 725|Gates passed / 25|Seconds|Worker KiB|Container peak bytes|',
     '|---|---:|---:|---:|---:|---:|---:|']
for name,d in runs.items():
    passed=sum(int(x['passed']) for g in d['families'].values() for x in g.get('scores',{}).values())
    out.append(f"|{name}|{d['reward']}|{d['counts']['pass']}|{passed}|{d['elapsed']:.3f}|{d['peak_kib']}|{d['container']}|")
out+=['',f"The full margin range is {min(margins):.3f}% to {max(margins):.3f}%. The longest oracle time leaves {580/worst:.2f}× against 580 seconds. Figures include grading. Both repeats returned identical per-panel sufficient statistics and scores for their respective seeds.",'',
    '## Loss detail','',
    'The ceiling fraction remaining is 100 × (1 − loss / limit). Full precision determines acceptance. Each control column shows its development loss. A star marks a failed gate.','',
    '|Scope|Axis|Limit|Dev|Margin|Fresh|Margin|Round 0|Strong|Static|Local confirmation|',
    '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for g,lim in limits.items():
    for j,axis in enumerate(axes):
        row=[g,axis,str(lim[j])]
        for name in ['dev1','fresh1']+negative[:4]:
            result=runs[name]['families'][g]['scores'][axis]
            x=result['loss']
            row.append(f"{x:.8f}"+('' if result['passed'] else ' ⋆'))
            if name in oracle:
                row.append(f"{100*(1-x/lim[j]):.2f}%")
        out.append('|'+'|'.join(row)+'|')
(r/'tables.md').write_text('\n'.join(out)+'\n')
meta={'status':'ready_for_b','round':1,'task_id':a.name,'subdomain':'T05_CSB','stack':'compbio-gpu',
      'gpu_required':False,'commit_sha':'e12aca6b49ee7208952467db4a2a9e2f79b98efb',
      'repo_url':'https://github.com/platinum-pedigree-consortium/platinum-pedigree-inheritance',
      'dev_seed':431967,'fresh_seed':int((r/'fresh.seed').read_text()),'docker_oracle_runs':4,
      'panels_per_suite':720,'gates_per_suite':25,'wrong_controls_failed':len(negative),
      'strong_baseline_failed_regimes':4,'r0_winner_reward':0.0,'minimum_margin_percent':min(margins),
      'maximum_margin_percent':max(margins),'runtime_headroom_factor':580/worst,
      'real_system_mechanisms':['Assembly phase and meiotic crossover disambiguation across linked phase assays',
      'Multigeneration sibling transmission and diploid repeat assignment',
      'Independent spanning-read validation and linked offspring evidence',
      'Callable per-child haplotype rates by motif family'],
      'receipts':'r1/logs','manifest':'r1/freeze.sha256'}
(r/'status.json').write_text(json.dumps(meta,indent=2)+'\n')
