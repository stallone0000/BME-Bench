from pathlib import Path
import re
t = Path('../../tasks')/Path.cwd().name
limits=[.142,.094,.060,.093,2.45e-7,2.45e-7]
caps=[.160,.105,.069,.108,2.50e-7,2.50e-7]
p=t/'environment/CONTRACT.md'
s=p.read_text().split('|---|---:|---:|')[0]+'|---|---:|---:|\n'
for k,l,c in zip(('State','Response','Occupancy','Readout','State bias','Occupancy bias'),limits,caps):
    s+=f'| {k} | {l} | {c} |\n'
p.write_text(s)
p=t/'tests/verify.py'
s=re.sub(r'^LIMIT = .*',f'LIMIT = np.array({limits})',p.read_text(),flags=re.M)
s=re.sub(r'^WORST = .*',f'WORST = np.array({caps})',s,flags=re.M)
p.write_text(s)
d=Path('stress')
d.mkdir(exist_ok=True)
for p in (t/'tests').iterdir():
    (d/p.name).write_text(p.read_text().replace('SEED = 19887','SEED = 67392041'))
