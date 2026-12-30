from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
old=a/'runs/frozen'
limits=[['0.00076','0.047','1.48','0.042','0.085','0.47'],['0.00128','0.058','2.60','0.057','0.095','0.70'],['0.26','0.58','2.16']]
judge=(old/'tests/judge.py').read_text().splitlines()
for i,line in enumerate(judge):
 for key,row in zip(['pool','limits','caps'],limits):
  if line.startswith(key+'=np.array('):judge[i]=key+'=np.array(['+', '.join(row)+'])'
contract=(old/'CONTRACT.md').read_text().splitlines()
start=next(i for i,line in enumerate(contract) if line.startswith('| Waveform loss |'))
for i in range(6):
 row=[limits[0][i],limits[1][i],limits[2][i-3] if i>=3 else '—']
 contract[start+i]='|'+contract[start+i].split('|')[1]+'| '+' | '.join(row)+' |'
(t/'tests/judge.py').write_text('\n'.join(judge)+'\n')
(t/'environment/CONTRACT.md').write_text('\n'.join(contract)+'\n')
