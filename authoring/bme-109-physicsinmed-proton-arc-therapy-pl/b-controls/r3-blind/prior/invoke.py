import json, pickle, sys
from pathlib import Path
case=pickle.load(sys.stdin.buffer)
sys.path.insert(0,'/workspace')
import trajectory
if Path(trajectory.__file__).resolve()!=Path('/workspace/trajectory.py'):
    raise ValueError('wrong module')
answer=trajectory.plan(case)
if type(answer)!=dict or set(answer)!={'choice','speed','trim'} or any(
        type(row)!=list or any(type(x)!=int for x in row) for row in answer.values()):
    raise ValueError('invalid return types')
wire=json.dumps(answer).encode()
if len(wire)>32768:
    raise ValueError('oversized return')
Path(sys.argv[1]).write_bytes(wire)
