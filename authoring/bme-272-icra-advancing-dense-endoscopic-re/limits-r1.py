from pathlib import Path
import sys,re
t=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
p=t/'tests/run_grader.py'
s=p.read_text()
keys=['scan_mm','position_mm','rotation_deg','depth_mm','normal_deg','color']
labels=['Readout (mm)','Position (mm)','Rotation (degrees)','Depth (mm)','Normal (degrees)','Color']
pooled=[.0575,.204,.303,.032,.975,.00475]
worst=[.067,.24,.35,.0415,1.145,.00515]
for scope,v in [('POOLED',pooled),('REGIME',worst)]:
 s=re.sub(scope+'_LIMITS = {[^}]*}',scope+'_LIMITS = {\n'+''.join(f'    "{k}": {x},\n' for k,x in zip(keys,v))+'}',s)
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().split('|---|---:|---:|')[0]+'|---|---:|---:|\n'
p.write_text(s+''.join(f'| {l} | {x} | {y} |\n' for l,x,y in zip(labels,pooled,worst)))
