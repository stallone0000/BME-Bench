from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def caps(s):
    return [round(float(x)/(.815 if s.startswith('pooled') else .801),4) for x in s.split()[1 if s.startswith('pooled') else 2:][:6]]
lines=(a/'dev2-cal.log').read_text().splitlines()
rows = [caps(l) for l in lines if l.startswith('case ')]
pool = caps(next(l for l in lines if l.startswith('pooled ')))
(t/'tests/limits.py').write_text(f'POOL = {pool}\nCAPS = [\n'+''.join(f'    {r},\n' for r in rows)+']\n')
doc=t/'environment/CONTRACT.md'
header='| Limit | Passage | Transit | Storage | Arrival (s) | Response | Flow |'
doc.write_text(doc.read_text().split(header)[0]+header+'\n|---|---:|---:|---:|---:|---:|---:|\n'+''.join('| '+str(key)+' | '+' | '.join(f'{v:.4f}' for v in row)+' |\n' for key,row in [('Pool',pool),*enumerate(rows,1)]))
