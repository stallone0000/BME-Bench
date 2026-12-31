from pathlib import Path
import json,sys
root = Path(__file__).parent
cal = [json.loads((root/r/'results.json').read_text())['metrics'] for r in sys.argv[1:]]
limits = {}
for region, scores in cal[0].items():
    limits[region]={}
    for key in scores:
        v=[c[region][key] for c in cal]
        nominal = sum(v)/len(v)
        # Center development and expected replication margins together.
        base = (nominal*.68+v[0]*.32) / (.812 if region=='pooled' else .802)
        c = round(min(v[0]/.766,max(v[0]/.844,base)),4)
        limits[region][key]=c
        print(region,key,*(round(i,4) for i in v),c,*(round(100*(1-i/c),2) for i in v))
for k,x in limits['pooled'].items():
    local = sum(limits[r][k] for r in limits if r!='pooled')/4
    if x>=local: raise ValueError((k,x,local))
p=Path('tests/verify.py')
s=p.read_text()
i=s.index('= {',s.index('CEILINGS:'))+2
j=s.index('\n\n# Direction vectors',i)
p.write_text(s[:i]+json.dumps(limits,indent=4)+s[j:])
p=Path('environment/CONTRACT.md')
s=p.read_text().split('| Pooled |')[0]
for r in ['pooled','early_yield','late_drag','elastic_recoil','shear_retention']:
    s+='| '+r.replace('_',' ').capitalize()+' | '+' | '.join(f'{x:.4f}' for x in limits[r].values())+' |\n'
p.write_text(s)
