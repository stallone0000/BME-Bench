"""Generate independent acquisition and assay runs around fixed bench protocols."""
import sys,json,numpy as np,wall
from pathlib import Path
from physics import history,target,errors
source=Path('/tests/specimens.py').read_text()
# Draw new material, optics and instrument settings before simulating.
source=source.replace('    rng=np.random.default_rng(seed)', '''    rng=np.random.default_rng(base+index)
    a,h=np.array([a,h])*rng.uniform(.999,1.001,2)
    m=np.asarray(m)*rng.uniform(.998,1.002,11)
    m[7]=design[i][3][7]
    m=m.tolist()
    T=rng.uniform(5,11)
    B=rng.uniform(-.025,.025)
    alpha=rng.uniform(.14,.47)''')
exec(source)
base=int(sys.argv[1])
fixtures=[]
for index,(original,*_) in enumerate(json.load(open('/tests/fixtures.json'))):
    c,m=specimen(index,wall.sweep)
    # A pressure controller replays each stress schedule with independent
    # setpoint and dwell deviations, keeping the same normalization hold.
    cmds=np.array(original['protocol'])
    rng=np.random.default_rng(base+100+index)
    cmds[1:,0]=np.clip(cmds[1:,0]*rng.uniform(.995,1.005,15),1.5,22)
    cmds[:,1]=np.clip(cmds[:,1]*rng.uniform(.99,1.01,16),18,60)
    c['protocol']=cmds.tolist()
    y=target(c,m,wall.sweep)
    baseline=history(c,m,c['protocol'],wall.sweep)
    fixtures.append([c,[a.tolist() for a in y],errors(baseline,y).tolist()])
print(json.dumps(fixtures,allow_nan=False,separators=(',',':')))
