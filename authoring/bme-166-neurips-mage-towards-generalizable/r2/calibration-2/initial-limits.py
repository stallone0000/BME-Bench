from pathlib import Path
import re
r=Path(__file__).resolve().parent
task=r.parents[2]/'tasks'/r.parent.name
rows=[
(129,57,49,373,37.6),
(132,58.5,50.6,380,38.3),
(141,62.5,53.7,405,41),
(139,61.5,52.8,400,40),
(132,58.5,50.5,380,38.6)]
for p in (task/'tests/workload.py',r/'b-replay/workload.py'):
    it=iter(sum(rows,()))
    s,n=re.subn(r'("(?:voltage|slope|rhythm|local_peak|representation)": )\d+\.\d+',lambda m:m[1]+str(float(next(it))),p.read_text())
    assert n==25
    p.write_text(s)
p=task/'tests/run_verifier.py'
p.write_text(p.read_text().replace('1.13','1.16'))
p=task/'environment/CONTRACT.md'
s=p.read_text().replace('1.13','1.16')
i=s.index('| 36,40,32 | 129')
end=s.index('\nEach of the 12',i)
table=''
for title,row in zip(('36,40,32','40,40,44','32,36,40','40,32,36','Pooled'),rows):
    table+='| '+title+' | '+' | '.join(map(str,row))+' |\n'
p.write_text(s[:i]+table+s[end:])
