from pathlib import Path
import re
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
limits=[
    [0.0081, 0.0136, 0.01325, 0.0249, 0.0269, 0.00925],
    [0.0080, 0.0134, 0.0124, 0.0244, 0.0265, 0.00865],
    [0.0086, 0.0121, 0.0125, 0.0225, 0.0240, 0.00805],
    [0.0081, 0.0133, 0.0126, 0.0243, 0.0264, 0.0085],
    [0.0081, 0.0131, 0.0119, 0.0238, 0.0262, 0.0084],
    [0.0086, 0.0131, 0.0130, 0.0242, 0.0261, 0.00895],
    [0.0081, 0.0129, 0.0124, 0.0236, 0.0256, 0.0085]
]
names='Oblique Split Shadow Late Memory Dropout Pooled'.split()
p=t/'environment/CONTRACT.md'
s=p.read_text()
start=s.index('\n',s.index('|---|---:',s.index('|Regime|')))+1
end=s.index('\n\nReward',start)
p.write_text(s[:start]+'\n'.join('|'+name+'|'+'|'.join(f'{v:.5f}' for v in row)+'|' for name,row in zip(names,limits))+s[end:])
p=t/'tests/verify.py'
p.write_text(re.sub(r'LIMITS = np.array\(\[.*?\]\)','LIMITS = np.array([\n'+''.join('    '+repr(x)+',\n' for x in limits)+'])',p.read_text(),flags=re.S))
