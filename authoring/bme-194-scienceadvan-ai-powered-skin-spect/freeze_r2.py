from pathlib import Path
import json,hashlib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pool,*local=json.loads((a/'ceilings.json').read_text())
assert all(sum(r[m] for r in local)/4>pool[m] for m in pool)
p=t/'tests/grade.py'
s=p.read_text()
s=s[:s.index('LIMITS_POOLED =')]+'LIMITS_POOLED = '+json.dumps(pool,indent=4)+'\nLIMITS_LOCAL = '+json.dumps(local,indent=4)+'\n\n'+s[s.index('METRICS ='):]
s=s.replace('lim = LIMITS_LOCAL[m]', 'lim = LIMITS_LOCAL[r_idx][m]').replace('.5f}', '.6f}')
s=s.replace('# 5: Severe readout', '# 4: Severe readout')
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().split('| Error |')[0]
p.write_text(s+'''| Error | Pooled | Turnaround | Motion | Chromatic mixing | Monitor and readout |
|---|---:|---:|---:|---:|---:|
'''+''.join('| '+m+' | '+' | '.join(f'{row[m]:.6f}' for row in [pool,*local])+' |\n' for m in pool))
(a/'frozen-r2.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(t))+'\n' for p in sorted(t.rglob('*')) if p.is_file()))
