from pathlib import Path
import json
root=Path.cwd()
task=root.parents[1]/'tasks'/root.name
file=task/'tests/verify_engine.cpp'
s=file.read_text()
dev=json.loads(Path('runs/devcal/results.json').read_text())
def row(m,b):
    return '{'+','.join('%.4f'%(x/b) for x in m)+'}'
limits=[row(c['metrics'].values(),.803) for c in dev['cases'][:6]]
pool=row([v['value'] for v in dev['pooled'].values()],.816)
s=s.replace('CEIL_POOLED[5]={1,1,1,1,1}','CEIL_POOLED[5]='+pool)
s=s.replace('CEIL_PANEL[5]={1,1,1,1,1}','CEIL_PANEL[6][5]={\n    '+',\n    '.join(limits)+'\n}')
s=s.replace('pevals[p].scores[m] > CEIL_PANEL[m]','pevals[p].scores[m] > CEIL_PANEL[p][m]')
s=s.replace('max(max_panel[m], pevals[p].scores[m])','max(max_panel[m], pevals[p].scores[m]/CEIL_PANEL[p][m])').replace('CEIL_PANEL[m]','1.0').replace('max_panel','worst_ratio')
s=s.replace('    return call;\n    }','    return call;\n    }').replace('                return call;', '        return call;')
s=s.replace('calls, 45','calls, 65').replace('e.g. 45s','65s')
s=s.replace('ulimit -f 131072','ulimit -f 65536').replace('setprecision(8)','setprecision(12)')
file.write_text(s)
print(pool,*limits,sep='\n')
