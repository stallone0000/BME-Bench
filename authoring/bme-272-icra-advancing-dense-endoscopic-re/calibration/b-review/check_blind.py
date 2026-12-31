from audit import *
from statistics import mean
import subprocess

assert subprocess.run(['sha256sum','-c',str(here/'frozen.sha256')],cwd=task,stdout=subprocess.DEVNULL).returncode==0
rows = []
runs = []
for n in [1,2]:
    f = Path(f'runs/final/blind{n}.log')
    text=f.read_text()
    reward, wall, peak = re.findall(r'reward=(\S+) elapsed=(\d+) peak=(\d+)',text)[0]
    assert float(reward)==1 and int(wall)<120 and int(peak)<3*2**30
    data = [list(map(float,line.split()[2:])) for line in text.splitlines() if line.startswith('group ')]
    assert len(data)==12
    rows.append(data)
    runs.append(f'{wall} s at {int(peak)/1048576:.1f} MiB')
assert rows[0]==rows[1]
summary = f'''
## Post-freeze independent replication

The entire task tree was SHA-256 frozen in frozen.sha256 before drawing a further independent seed ({Path('blind.seed').read_text().strip()}). Both additional runs earned 1.0 with identical unrounded rows. The measurements were {' and '.join(runs)}. All hashes verified after both runs. To repeat the pair, run `bash run.sh oracle "$(cat blind.seed)"` twice from the authoring directory. Receipts are runs/final/blind1.log and runs/final/blind2.log.

| Axis | Pooled | Margin | Worst | Margin |
|---|---:|---:|---:|---:|
'''
for i,(col,name) in enumerate(zip(zip(*rows[0]),['Position (mm)','Rotation (deg)','Depth (mm)','Normal (deg)','RGB'])):
    a,b=mean(col),max(col)
    ma,mb=100*(1-a/bounds['LIMIT'][i]),100*(1-b/bounds['WORST'][i])
    summary+=f'| {name} | {a:.7f} | {ma:.2f}% | {b:.7f} | {mb:.2f}% |\n'
print(summary)
p=Path('A-REPORT.md')
p.write_text(p.read_text().split('## Post-freeze')[0].rstrip()+'\n'+summary)
