"""Recover file edits from the winning trajectory. Run in the private task directory."""
import json, shlex, sys, hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
archive=here.parents[2]/'easy-pool'/(here.parent.name+'__round-1')
log=Path(sys.argv[1])
out=here.parent/'a-controls'/'r1_winner'
files={'circuit.py':(archive/'environment/circuit.py').read_text()}
for i,line in enumerate(log.read_text().splitlines()):
    if i not in (22,27,49,72,84,110,113,117,132,138,152,185,200): continue
    item=json.loads(line)['item']
    assert item['exit_code']==0
    cmd=shlex.split(item['command'])[2]
    if i in (22,27):
        block=cmd.split("receiver.py <<'PY'\n",1)[1].split('\nPY\n')[0].removesuffix('\nPY')
        files['receiver.py']=files.get('receiver.py','').replace('np.zeros((29,14*n))','np.zeros((42,14*n))')+block+'\n'
        if i==22: continue
    edit=cmd.split("python3 - <<'PY'\n",1)[1].split('\nPY\n',1)[0]
    import io
    class Sink(io.StringIO):
        def write(self,s):
            files[self.name]=s
            return len(s)
    def handle(name,mode='r'):
        assert name in files
        x=Sink(files[name])
        x.name=name
        return x
    exec(edit,{'__builtins__':{'open':handle,'len':len}})
for name,data in files.items():
    compile(data,name,'exec')
    print(name,len(data),len(data.splitlines()),hashlib.sha256(data.encode()).hexdigest())
    (out/name).write_text(data)
