from pathlib import Path
import statistics
rows=[[] for _ in range(5)]
for path in ['devprep','more']:
 for line in Path('r1',path,'run.log').read_text().splitlines():
    if len(line.split())!=8:continue
    rows[int(line[0])].append(list(map(float,line.split()[2:])))
for group in [sum(rows,[])]+rows:
 print(len(group),[round(statistics.mean(col),5) for col in zip(*group)], [round(statistics.mean(col)/(.825 if len(group)>5 else .797),5) for col in zip(*group)])
