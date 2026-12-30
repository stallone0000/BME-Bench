import importlib.util
import json
import pickle
import sys
from pathlib import Path

case=pickle.loads(Path(sys.argv[1]).read_bytes())
sys.path.insert(0,'/workspace')
path=Path('/workspace/trajectory.py')
spec=importlib.util.spec_from_file_location('trajectory',path)
mod=importlib.util.module_from_spec(spec)
sys.modules['trajectory']=mod
exec(compile(path.read_bytes(),str(path),'exec'),mod.__dict__)
result=mod.plan(case)
if (type(result) is not dict or set(result)!={'choice','speed','trim'}
    or any(type(v) is not list or any(type(i) is not int for i in v)
           for v in result.values())):
    raise ValueError('invalid schema')
payload=json.dumps(result).encode()
if len(payload)>32768:
    raise ValueError('payload too large')
Path(sys.argv[2]).write_bytes(payload)
