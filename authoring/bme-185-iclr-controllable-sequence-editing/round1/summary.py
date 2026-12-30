"""Check traces and emit the private receipt tables, using unrounded JSON values."""
from pathlib import Path
import json, re, hashlib
a=Path(__file__).resolve().parent
runs=a/'runs'
axes=('increment','direct','indirect','contrast','offset')
def log(key):
    s=(runs/(key+'.log')).read_text()
    d=json.JSONDecoder().raw_decode(s[s.index('{\n  "counts"'):])[0]
    assert d['reward']==float(re.search(r'^reward=(.*)$',s,re.M)[1])
    d['wall']=int(re.search(r'^elapsed_ns=(.*)$',s,re.M)[1])/1e9
    d['memory']=int(re.search(r'^peak=(.*)$',s,re.M)[1])/2**20
    return d
def measurements(d):
    return {x['name']:x['metrics'] for x in d['cases'] if 'value' in x['metrics']}
def tables(d):
    m=measurements(d)
    for metric in axes:
        p=m['pooled_'+metric]
        entries={k:v for k,v in m.items() if not k.startswith('pooled') and k.endswith('_'+metric)}
        name=min(entries,key=lambda i:entries[i]['headroom_pct'])
        c=entries[name]
        yield metric,p,name.rsplit('_',1)[0],c
def fmt(x):return f"{x['value']:.8f} | {x['limit']:.5f} | {x['headroom_pct']:.2f}%"
def main():
    for line in (runs/'freeze.sha256').read_text().splitlines():
        digest,f=line.split()
        assert hashlib.sha256((a.parent.parent/'tasks'/a.name/f).read_bytes()).hexdigest()==digest
    results={}
    for suite in ['dev','fresh']:
        d=log('oracle-'+suite+'-final')
        print('###',suite,'seed',(a/(suite+'.seed')).read_text().strip(),'\n')
        print('| Metric | Pooled | Limit | Margin | Tightest cohort | Score | Limit | Margin |')
        print('|---|---:|---:|---:|---|---:|---:|---:|')
        for metric,p,reg,c in tables(d):
            print(f'| {metric} | {fmt(p)} | {reg} | {fmt(c)} |')
            assert all(15<=v['headroom_pct']<=24 for v in [p,c])
        print()
        ms=[x['headroom_pct'] for x in measurements(d).values()]
        assert len(ms)==55 and min(ms)>=15 and max(ms)<=28
        print(f'All 55 individual margins span {min(ms):.2f}% to {max(ms):.2f}%.\n')
        for suffix in ['final','repeat']:
            x=log('oracle-'+suite+'-'+suffix)
            assert x['reward']==1 and x['counts']['pass']==68
            assert measurements(x)==measurements(d)
            assert x['memory']<=3072 and x['wall']<=150
            results[suite+' '+suffix]=x
    print('| Oracle | Pass | Wall seconds | Budget / wall | Peak MiB |')
    print('|---|---:|---:|---:|---:|')
    for key,x in results.items():
        print(f"| {key} | 68/68 | {x['wall']:.3f} | {600/x['wall']:.2f}× | {x['memory']:.1f} |")
    print()
    print('## Discrimination on dev\n')
    print('| Candidate | Checks passed | Reward | Regimes with ≥2 misses | Pooled misses | Seconds |')
    print('|---|---:|---:|---:|---:|---:|')
    for name in ('r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop'):
        x=log(name+'-dev-final')
        assert x['reward']==0
        families=x['families']
        regimes=[v for k,v in families.items() if k!='pooled' and v['total']==6]
        failed=sum(v['fail']>=2 for v in regimes)
        assert name!='strong_competent_baseline' or failed>=4
        if name=='r0_winner':
            assert failed and families['washout']['fail']==5
        c=x['counts']
        pooled=str(families['pooled']['fail'])+'/5' if 'pooled' in families else '—'
        cases=f'{failed}/{len(regimes)}' if regimes else '—'
        print(f"| `{name}` | {c['pass']}/{c['total']} | 0.0 | {cases} | {pooled} | {x['wall']:.3f} |")
    print('\n| Run | Increment | Direct | Indirect | Contrast | Offset |')
    print('|---|---:|---:|---:|---:|---:|')
    for name in ('r0_winner','strong_competent_baseline','decoupled_or_static'):
        vals=measurements(log(name+'-dev-final'))
        for key in ('washout','pooled'):
            if key+'_increment' not in vals: continue
            row=[vals[key+'_'+metric] for metric in axes]
            print('|',name,key,'|',' | '.join(f"{m['value']:.8f}" for m in row),'|')
            if name=='r0_winner' or (name=='strong_competent_baseline' and key=='pooled'):
                print('|',key,'limits |',' | '.join(f"{m['limit']:.5f}" for m in row),'|')
if __name__=='__main__': main()
