from stats import *
from statistics import mean
names=sys.argv[1:] or ['tuned1','tuned2','tuned3']
data=[matrix(result(n))[0] for n in names]
rows=[list(zip(*r)) for r in zip(*data)]
digits=[5,5,3,4,1,6]
limits=[]
for i,row in enumerate(rows):
    def limit(col,scale):
        l,h=min(col),max(col)
        target=(l+h)/1.61
        if i==6: target=min(mean(col)/.82,mean(x[scale] for x in limits)*.993)
        if i==5 and scale==4: return 72.3
        return round(max(h/.849,min(l/.761,target)),digits[scale])
    limits.append([limit(c,k) for k,c in enumerate(row)])
for row,lim in zip(rows,limits):
    print(lim,' '.join('%4.1f-%4.1f'%(100*(1-max(c)/x),100*(1-min(c)/x)) for c,x in zip(row,lim)))
print('pooled vs individual', [round(100*(1-v/mean(c)),2) for v,c in zip(limits[-1],zip(*limits[:-1]))])
if sys.argv[1:]:quit()
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/regimes.py'
s=p.read_text()
key=['voltage','voltage_change','delay','position','work','area']
tp=[176,186,168,174,180,162]
lines=['METRICS = '+repr(tuple(key)), 'POOLED_LIMITS = dict(zip(METRICS, '+repr(tuple(limits[-1]))+'))','PROFILE_LIMITS = {']
for c,l in zip(tp,limits):
    lines.append(f'    {c}: {tuple(l)},')
lines.append('}')
s=s[:s.index('POOLED_LIMITS =')].split('METRICS =')[0]+'\n'.join(lines)+'\n\n'+s[s.index('_T_IDX ='):]
s=s[:s.index('def is_high_electrical_load(') if 'def is_high_electrical_load(' in s else s.index('def regime_limits(')]+'''def regime_limits(cfg):
    return dict(zip(METRICS, PROFILE_LIMITS[cfg["tp"]]))


'''+s[s.index('def _readonly_copy'):]
p.write_text(s)
p=t/'tests/verify.py'
p.write_text(p.read_text().replace('"high_electrical_load": reg.is_high_electrical_load(cfg),','"tp": cfg["tp"],'))
p=t/'environment/CONTRACT.md'
table=['| Profile by tp | Voltage | Change | Delay | Position | Work | Area |','|---|---:|---:|---:|---:|---:|---:|']
for name,row in zip(tp+['Pooled'],limits):
    table.append('| '+' | '.join(map(str,[name]+row))+' |')
s=p.read_text()
s=s[:s.index('LIMITS') if 'LIMITS' in s else s.index('| Profile by tp')]+ '\n'.join(table)+'\n\n'+s[s.index('* For voltage'):]
p.write_text(s)
