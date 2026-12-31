from pathlib import Path
import sys,re
limits,caps=[line.split() for line in sys.argv[1:3]]
assert len(limits)==len(caps)==6
p=Path("tests/grade.py")
s=p.read_text()
for label,vals in zip(['LIMITS','CAPS'],(limits,caps)):
 s=re.sub('^'+label+' = .*$',label+' = np.array(['+', '.join(vals)+'])',s,flags=re.M)
p.write_text(s)
p=Path("environment/CONTRACT.md")
table=['| Metric | Pooled maximum | Session maximum |','|---|---:|---:|']
for name,l,c in zip(['Missing error','Live error','Feature loss','Motor error','Slow error','Change error'],limits,caps):
 table.append(f'| {name} | {l} | {c} |')
p.write_text(re.sub(r'LIMIT_TABLE|\| Metric [^\n]*\n(?:\|[^\n]+\n){6}\|[^\n]+', '\n'.join(table),p.read_text()))
