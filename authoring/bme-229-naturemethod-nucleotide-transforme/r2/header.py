from adapt_paths import *
import ast,sys,json,shutil,subprocess
def set_limits(vals):
 axes=['State','Response','Occupancy','Readout','Cache','Drift']
 for f in ['tests/verify_driver.py','tests/replay_worker.py']:
    p=t/f
    data=p.read_text()
    for name,vs in zip(['POOLED','WORST'],vals):
        literal='{\n'+''.join(f'    "{ax}": {v},\n' for ax,v in zip(axes,vs))+'}'
        data=re.sub(name+r'_LIMITS = \{.*?\}',name+'_LIMITS = '+literal,data,flags=re.S)
    p.write_text(data)
 p=t/'environment/CONTRACT.md'
 s=p.read_text().split('| State |')[0]
 p.write_text(s+''.join(f'| {a} | {v} | {w} |\n' for a,v,w in zip(axes,*vals)))
def suite(name,offset):
 d=Path(name)
 shutil.copytree(t/'tests', d)
 p=d/'hidden_regimes.py'
 p.write_text(p.read_text().replace(('OFFSET = '+str(809000)),f'OFFSET = {offset}'))
def scores(x):
 s=json.loads(Path(x+'/results.json').read_text())['summary']
 return [list(s[y].values()) for y in ['pooled','worst']]
