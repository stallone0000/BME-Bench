from pathlib import Path
T=Path('../../tasks')/Path.cwd().name
def rows(name):
    lines=[s.split() for s in open('logs/'+name+'.log') if s.startswith(('case','pooled'))]
    assert len(lines)==13
    return [list(map(float,line[2:8])) for line in lines[:-1]]+[list(map(float,lines[-1][1:]))]
caps=[]
for i,(x,y) in enumerate(zip(rows('cal'),rows('validation'))):
    caps.append([round((a+b)*.5/(.805 if i<12 else .8225),6) for a,b in zip(x,y)])
(T/'tests/limits.py').write_text('CAPS = [\n'+''.join('    '+str(r)+',\n' for r in caps)+']\n')
routes=['P→E','E→P','PE→B','B→E','BE→P','E→B','PE→E','B→B','PBE→P','PBE→B','P→P','PBE→E','Pooled']
Path('table').write_text(''.join('| '+s+' | '+' | '.join(f'{x:.6f}' for x in r)+' |\n' for s,r in zip(routes,caps)))
