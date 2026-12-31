from compare import *
from statistics import mean
import hashlib
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
cols='ABCDEF'
cal=[data(name) for name in sys.argv[1:]]
gates={}
for key in cal[0]:
    vals=[row[key] for row in cal]
    target=.823 if key.startswith('pooled') else .804
    cap=mean(vals)/target
    scope,metric=key.rsplit('_',1)
    gates.setdefault(scope,{})[metric]=round(cap,6)
for k in cols:
    assert gates['pooled'][k]<mean(row[k] for s,row in gates.items() if s!='pooled')
table='\n'.join('| '+s.title()+' | '+' | '.join(f'{v:.6f}' for v in row.values())+' |' for s,row in gates.items())
print(table)
p=t/'tests/hidden_grader.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS:')]+'LIMITS = '+json.dumps(gates,indent=4)+'\n\n'+s[s.index('REGIME_BLOCKS:'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('\n',s.index('|---|---:|---:|---:|---:|---:|---:|'))]+'\n'+table+'\n\n'+s[s.index('The host also runs'):])
for x in cal:
    m=[100*(1-x[k]/gates[k[:-2]][k[-1]]) for k in x]
    print(min(m),max(m))
