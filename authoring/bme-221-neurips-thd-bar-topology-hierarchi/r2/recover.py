from pathlib import Path
import json,sys,shlex
src=Path(sys.argv[1])/"agent/codex.txt"
cmd={}
for line in src.open():
    s=json.loads(line).get('item',{})
    if s.get('exit_code')==0 and s['id'] in ['item_10','item_17','item_23']:
        cmd[s['id']]=shlex.split(s['command'])[-1]
one=cmd['item_10']
two=cmd['item_17']
path=Path("a-controls/r1_winner")
base=(Path(sys.argv[2])/'environment/model/norm_ms_quantizer.py').read_text()
norm=base[:base.index('    # Editable streaming encoder')]+one.split("]+'''")[1].split("'''")[0]
(path/'norm_ms_quantizer.py').write_text(norm)
body=one.split("cat > model/streaming_encoder.py <<'PY'\n")[1].split("\nPY\n")[0]+'\n'
(path/'initial.txt').write_text(body)
(path/'edit.txt').write_text(two)
import ast
s=body.replace('import math\n\n','').replace('from numba import njit\n','')
idx=0
for n in ast.parse(two.split("\n",1)[1].split("\nPY\n")[0]).body:
    if not isinstance(n,ast.Assign) or not isinstance(n.targets[0],ast.Name) or n.targets[0].id!="s": continue
    x=n.value
    if isinstance(x,ast.BinOp):
        left=ast.unparse(x.left.left.slice.upper)
        right=ast.unparse(x.right.slice.lower)
        start,end=[('@njit','class StreamingEncoder:'),('        leaf_mass = []','        conditional ='),('        empty = np.empty','        self.started = True')][idx]
        idx+=1
        lo,hi=s.index(start),s.index(end)
        assert (left,right)==('lo','hi')
        s=s[:lo]+ast.literal_eval(x.left.right)+s[hi:]
    elif isinstance(x,ast.Call) and isinstance(x.func.value,ast.Name):
        s=s.replace(*map(ast.literal_eval,x.args))
assert len(s.splitlines())==279
compile(s,'winner','exec')
(path/'streaming_encoder.py').write_text(s)
(path/'initial.txt').unlink()
(path/'edit.txt').unlink()
