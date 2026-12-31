from metrics import *
ceils=[
 [18.46,2.07,8.22,.550,.218,.425],
 [17.55,2.155,8.43,.560,.227,.38],
 [17.65,2.145,8.29,.560,.217,.38],
 [16.60,1.96,7.54,.524,.198,.498],
 [22.88,2.21,8.86,.598,.253,.45]]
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
