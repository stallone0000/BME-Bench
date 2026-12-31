from pathlib import Path
import sys,json,ast,re
t=Path(sys.argv[1])
p=t/'tests/verifier.py'
v=p.read_text()
c=t/'environment/CONTRACT.md'
s=c.read_text().split('| Covariance |')[0]
bounds=[]
for name,scope in [('POOLED_LIMITS','pooled'),('REGIME_LIMITS','max_regime')]:
    vals=[json.loads(Path(f+'.json').read_text())[scope] for f in sys.argv[2:]]
    limits={}
    for k in vals[0]:
        val=[row[k] for row in vals]
        lo=max(val)/.849
        hi=min(val)/.761
        bound=round((lo+hi)*.5,3)
        if scope=="max_regime": bound={"Miss":.232,"False":.440}.get(k,bound)
        print(scope,k, *(round(x,5) for x in val),bound, *(round(100*(1-x/bound),3) for x in val))
        limits[k]=bound
    bounds.append(limits)
    v=re.sub(name+r' = \{[^}]+\}',name+' = '+json.dumps(limits,indent=4),v)
for k in bounds[0]:
    s+=f'| {k} | {bounds[0][k]:.3f} | {bounds[1][k]:.3f} |\n'
p.write_text(v)
c.write_text(s)
