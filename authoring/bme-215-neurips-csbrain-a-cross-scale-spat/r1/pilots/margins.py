from pathlib import Path
import ast,statistics,sys
t=Path('../../tasks')/Path.cwd().name
L=ast.literal_eval((t/'tests/run_verifier.py').read_text().split('LIMITS = ')[1].split('CONFORMANCE_TOL')[0])
for job in sys.argv[1:]:
 rows=[[] for _ in range(5)]
 for line in Path('r1',job,'run.log').read_text().splitlines():
    if len(line.split())!=8:continue
    rows[int(line[0])].append(list(map(float,line.split()[2:])))
 print(job)
 for i,group in enumerate([sum(rows,[])]+rows):
    if group: print(i,len(group), ' '.join(f'{100*(1-statistics.mean(col)/lim):5.1f}' for col,lim in zip(zip(*group),L[i])))
