import sys,json
from pathlib import Path
fields='body tracking shear jerk thermal aim max_tip max_dose min_gap max_work'.split()
def read(file):
    data=json.loads(Path(file,'results.json').read_text())['cases'][1:]
    return [(d['name'],[d.get(x,0) for x in fields]+d.get('actuator_ratios',[0]*3)) for d in data]
if __name__=='__main__':
 for name in sys.argv[1:]:
    try: rows=read(name)
    except Exception: continue
    print(name,' '.join(fields+['trim','incr','pos']))
    def line(label,values):print('%16s'%label, ' '.join('%6.3f'%v for v in values))
    if len(sys.argv)<4:
        for n,row in rows[:-1]:line(n,row)
    x=[row for n,row in rows[:-1]]
    if len(x):
        m=[max(z) for z in zip(*x)]; m[8]=min(z[8] for z in x)
        line('worst',m)
        line(*rows[-1])
        print([z.index(v) for z,v in zip(zip(*x),m)])
