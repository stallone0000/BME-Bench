from pathlib import Path
T=Path('../../tasks')/Path.cwd().name
lines=[s.split() for s in open('double.log') if s.startswith(('case','pooled'))]
def row(r):
    return [round(1.238*float(x),5) for x in r[-5:]]
caps=[row(r) for r in lines[:-1]]
pool=row(lines[-1])
(T/'tests/limits.py').write_text('POOL = '+str(pool)+'\nCAPS = [\n'+''.join('    '+str(r)+',\n' for r in caps)+']\n')
routes=['P→E','E→P','PE→B','B→E','BE→P','E→B','PE→E','B→B','PBE→P','PBE→B','P→P','PBE→E','Pooled']
Path('table').write_text(''.join('| '+s+' | '+' | '.join(f'{x:.5f}' for x in r)+' |\n' for s,r in zip(routes,caps+[pool])))
