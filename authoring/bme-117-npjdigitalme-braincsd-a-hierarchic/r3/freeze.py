from pathlib import Path
import math,json
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
def reduce(file):
 scans=[row['errors'] for row in json.loads((a/'r3/balanced'/file/'results.json').read_text())['cases'] if 'errors' in row]
 assert len(scans)==30
 def rms(x):return [math.sqrt(sum(v*v for v in row)/len(row)) for row in zip(*x)]
 return [rms(scans[i::10]) for i in range(10)]+[rms(scans)]
rows=[]
for i,(dev,cal,third) in enumerate(zip(reduce('cal1'),reduce('cal2'),reduce('cal3'))):
 name='R%02d'%(i+1) if i<10 else 'Pooled'
 limits=[(x+y+w)/2.385 for x,y,w in zip(dev,cal,third)]
 print(name,*['%.1f/%.1f'%(100-100*x/z,100-100*y/z) for x,y,z in zip(dev,cal,limits)])
 rows.append([name]+['%.6f'%z for z in limits])
p=t/'tests/evaluate.py'
s=p.read_text()
s=s[:s.index('limits =')]+'limits = np.array([\n'+''.join('    ['+', '.join(row[1:])+'],\n' for row in rows)+'])\n'+s[s.index('axes ='):]
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('| R01 |')]+''.join('| '+' | '.join(row)+' |\n' for row in rows)+s[s.index('\nEvery comparison'):]
p.write_text(s)
