from pathlib import Path
import sys, json
T=Path(__file__).resolve().parents[2]/'tasks'/Path(__file__).resolve().parent.name
runs=[[c['value'] for c in json.loads(Path('runs',name,'results.json').read_text())['cases'][3:]] for name in sys.argv[1:]]
limits=[]
for i in range(13):
    lim=[round(sum(r[5*i+k] for r in runs)/len(runs)/(.804 if i<12 else .824),6) for k in range(5)]
    limits.append(lim)
(T/'tests/limits.py').write_text("limits = [\n"+''.join(f"    {l},\n" for l in limits)+"]\n")
Path("table").write_text(''.join('| '+('R%02d'%(i+1) if i<12 else 'Pooled')+' | '+' | '.join('%.6f'%a for a in lim)+' |\n' for i,lim in enumerate(limits)))
