from pathlib import Path
import sys,re
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
mean,peak=sys.argv[1:3]
f=t/'tests'/'grade.py'
s=f.read_text()
for key,v in [('MEAN',mean),('SINGLE',peak)]:
    assert len(v.split())==6
    vals=', '.join('"'+v+'"' for v in v.split())
    s=re.sub(key+r'_LIMITS = limits\(.*?\)',key+'_LIMITS = limits('+vals+')',s)
f.write_text(s)
f=t/'environment'/'CONTRACT.md'
s=f.read_text().splitlines()
for k in range(6):
    i=next(j for j,line in enumerate(s) if line.startswith('| Active storage |'))+k
    s[i]=s[i].rsplit('|',3)[0]+'| '+mean.split()[k]+' | '+peak.split()[k]+' |'
f.write_text('\n'.join(s)+'\n')
