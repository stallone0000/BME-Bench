from pathlib import Path
import json,sys
root=Path(__file__).resolve().parent
axes='tissue interface linear moment marker deformation'.split()
def read(p):
    r=json.loads(p.read_text())
    groups=[]
    for a in axes:
        c=[i for i in r['cases'] if i['family']==a]
        mean=next(i for i in r['cases'] if i['family']=='pooled' and i['name']==a)
        if mean['value'] is None:return r,[]
        groups.append((mean,max(c,key=lambda v:v['value'])))
    return r,groups
def margin(c):
    return 100*(1-c['value']/c['limit'])
if __name__=='__main__':
    for p in sorted(root.glob('*-results/*.json')):
        r,g=read(p)
        print(p.parent.name,p.stem,r['counts']['pass'],round(r['seconds'],2))
        if g:
            for row in zip(*g):print(' '.join(f'{margin(c):.2f}' for c in row))
