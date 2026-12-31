from check import *
task=here.parents[3]/'tasks'/here.parents[1].name
v=task/'tests/run_eval.py'
p=task/'environment/CONTRACT.md'
old=get('shipped')['ceilings']
new={k:dict(l) for k,l in old.items()}
new['R01'].update(Identity=.18,State=.085)
new['R02'].update(Identity=.199,State=.094,Context=.0368)
new['R03'].update(Identity=.187,State=.088,Context=.034,Contrast=.199)
doc=p.read_text()
s=v.read_text()
for m in axes:
 def line(d): return '| '+m+' | '+' | '.join(str(d[k][m]) for k in ('pooled','R01','R02','R03','R04'))+' |'
 assert line(old) in doc
 doc=doc.replace(line(old),line(new))
for k in old:
 def values(d):return str(tuple(d[k][m] for m in axes))
 assert values(old) in s
 s=s.replace(values(old),values(new))
v.write_text(s)
p.write_text(doc)
