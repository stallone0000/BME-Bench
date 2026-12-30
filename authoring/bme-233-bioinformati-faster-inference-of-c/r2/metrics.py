import numpy as np,json,sys
from pathlib import Path

def stats(name,detail=False):
 q=json.loads(Path('r2/'+name+'.json').read_text())
 panels=[c for c in q['cases'] if c['family'].startswith('panel')]
 print(name,q['counts'],q['cases'][-1]['details'])
 if not panels or any('axis_scores' not in c['details'] for c in panels):
    print(str([c for c in q['cases'] if not c['pass']])[:900]);return
 x=np.array([c['details']['axis_scores'] for c in panels])
 limits=np.array([c['details']['ceiling'] for c in panels][::3]+[q['cases'][-2]['details']['limit']])
 vals=np.vstack((x.reshape(4,3,5).max(axis=1),x.mean(axis=0)))
 if detail:
    for c,v in zip(panels,x):
        print(c['name'],v,[p['horizon'] for p in c['details']['peaks']])
    print([c['details'] for c in q['cases'] if not c['pass'] and not c['family'].startswith(('panel','pooled'))][:2])
 print(vals)
 print('margin',np.round(100*(1-vals/limits),1))
 return vals
if __name__=='__main__':
 np.set_printoptions(precision=5,suppress=True)
 for name in sys.argv[1:]:
    stats(name,True)
