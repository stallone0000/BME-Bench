from metrics import *
ceils=[
 [18.30,2.054,8.13,.550,.218,.425],
 [17.55,2.115,8.40,.560,.227,.38],
 [17.65,2.145,8.46,.574,.22,.38],
 [16.42,1.92,7.34,.524,.198,.52],
 [22.45,2.21,8.70,.601,.253,.46]]
for name in ['oracle_power-dev','oracle_power-541721']:
 if Path('r1',name,'results.json').exists():
  print(name)
  show(scores(name))
  show(headroom(scores(name),ceils))
if __name__=='__main__':
 import sys
 if 'write' not in sys.argv: sys.exit()
 assert all(a<sum(col)/4 for a,col in zip(ceils[0],zip(*ceils[1:])))
 t=Path(os.environ['t'])
 p=t/'tests/evaluate.py'
 s=p.read_text()
 p.write_text(s[:s.index('CEILINGS_POOLED =')]+f'CEILINGS_POOLED = dict(zip(AXES, {ceils[0]}))\nLIMITS = [\n'+''.join('    '+repr(row)+',\n' for row in ceils[1:])+']\n'+s[s.index('MAX_RSS_KIB ='):])
 p=t/'environment/CONTRACT.md'
 s=p.read_text().split('| Pooled |')[0]
 p.write_text(s+''.join('| '+name+' | '+' | '.join(map(str,row))+' |\n' for name,row in zip(['Pooled','Drift','Reseating','Impulses','Combined'],ceils)))
