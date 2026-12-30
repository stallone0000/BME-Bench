from pathlib import Path
import math,json,re
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
v=[c['penalties'] for c in json.load(open('repair2/oracle_cal/results.json'))['cases']]
classes=[1,3,2,3,1,2,3,2,1,0,3,4]
rows=[[math.ceil(max(col)*10000/.835)/10000 for col in zip(*vals)] for vals in [[x for x,c in zip(v,classes) if c==i] for i in range(5)]+[v[-1:]]]
print(rows)
p=t/'tests/reference.py'
s=p.read_text()
p.write_text(s[:s.index('LIMITS =')]+'LIMITS = np.array([\n'+''.join('    '+str(r)+',\n' for r in rows)+'])\n\n'+s[s.index('def evaluate'):])
p=t/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('| --- |')+len('| --- | ---: | ---: | ---: | ---: | ---: |\n')]+''.join('| '+label+' | '+' | '.join(f'{x:.4f}' for x in row)+' |\n' for label,row in zip(['D < 224, F = 6–7','D < 224, F = 8–9','D < 224, F = 10–11','D < 224, F = 12','D ≥ 224','Pooled'],rows))+s[s.index('\nReward is'):])
p=a/'a-controls/strong_competent_baseline/core/panel.cpp'
p.write_text(re.sub('double limits.*;', 'double limits[5][5]='+str(rows[:5]).replace('[','{').replace(']','}')+';',p.read_text().replace('limits[B/2-6]', 'limits[D>=224 ? 4 : (F-6)/2]')))
