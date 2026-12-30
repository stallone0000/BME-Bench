from pathlib import Path
import secrets,re
path=Path(__file__).parent
w=path/'heldout/workload.py'
s=w.read_text()
def draw(m):
    new=secrets.randbits(32)
    print(m[0],new)
    return 'seed='+str(new)
s,n=re.subn('seed=202607[0-9]{2}',draw,s)
assert n==5
w.write_text(s)
