import sys
from pathlib import Path
target=Path('../../tasks')/Path.cwd().name
ordinary,bank,high,combined,pooled=sys.argv[1:]
def vals(string):
    return [format(float(v)/k,".9f").rstrip("0") for v,k in zip(string.split(),(1000,1000,1000,1000000),strict=True)]
p=target/'tests/judge.py'
s=p.read_text()
def arr(group):return '['+', '.join(vals(group))+']'
p.write_text(s[:s.index('        pooled.extend(values)')+len('        pooled.extend(values)\n')]+f'''        if name == 'banks':
            limits = {arr(bank)}
        elif s < 8:
            limits = {arr(ordinary)}
        elif s < 11:
            limits = {arr(high)}
        else:
            limits = {arr(combined)}
        score(name,values,limits)
    score('pooled',pooled,{arr(pooled)})
'''+s[s.index('\nthreading.Thread'):])
p=target/'environment/CONTRACT.md'
s=p.read_text()
rows=''
for k,v in zip(['Pooled','Ordinary session except bank loss','Bank loss session','High-pickup session','Combined session'],[pooled,ordinary,bank,high,combined]):
    rows+='| '+k+' | '+' | '.join(format(float(x),'.9f').rstrip('0') for x in vals(v))+' |\n'
p.write_text(s[:s.index('| Pooled |')]+rows+s[s.index('\nReward is'):])
