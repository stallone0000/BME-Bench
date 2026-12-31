from pathlib import Path
import ast,statistics,json
t=Path('../../tasks')/Path.cwd().name
limits=ast.literal_eval((t/'tests/run_verifier.py').read_text().split('LIMITS = ')[1].split('CONFORMANCE_TOL')[0])
for d,x in [('dev','extra-alpha-dev'), ('unseen','extra-alpha-pre'), ('final/validation',None),('final/dev',None)]:
 if not Path('r1',d,'run.log').exists(): continue
 groups=[[] for _ in range(5)]
 for key in filter(bool, [d,x]):
    for line in Path('r1',key,'run.log').read_text().splitlines():
        tok=line.split()
        if len(tok)==8:groups[int(line[0])].append(list(map(float,tok[2:])))
 print(d)
 rows=[[statistics.mean(c) for c in zip(*g)] for g in groups]
 if all(rows): pooled=[statistics.mean(c) for c in zip(*rows)]
 else: pooled=[]
 for i,row in enumerate([pooled]+rows):
    if row: print(i, len(groups[i-1]) if i else 'P', ' '.join(f'{100*(1-v/l):5.2f}' for v,l in zip(row,limits[i])))
