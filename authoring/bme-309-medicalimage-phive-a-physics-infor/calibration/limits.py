from pathlib import Path
import json,re,sys
t=Path(sys.argv[1])
p=t/'tests/grade.py'
s=p.read_text()
c=t/'environment/CONTRACT.md'
doc=c.read_text().split('| Metric |')[0]
limits=[[.0487,.060,.258,.295,.329,.026],[.053,.066,.288,.358,.381,.0284]]
for row,key in zip(limits,('POOLED','WORST')):
    s=re.sub('^'+key+' = .*',key+' = np.array('+str(row)+')',s,flags=re.M)
p.write_text(s)
table='| Metric | Pooled maximum | Each regime maximum |\n|---|---:|---:|\n'
for key,x,y in zip('Amplitude Ratio Field Background Spectrum Uncertainty'.split(),*limits):
    table+=f'| {key} | {x} | {y} |\n'
c.write_text(doc+table)
