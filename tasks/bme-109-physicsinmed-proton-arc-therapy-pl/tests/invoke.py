import importlib.util
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, '/tests')
from phantoms import generate

case = generate(int(sys.argv[1]))
sys.path[0] = '/workspace'
source = Path('/workspace/trajectory.py')
if not source.read_bytes().startswith(Path('/tests/motion.py').read_bytes()):
    raise ValueError('changed motion library')
spec = importlib.util.spec_from_file_location('trajectory', source)
module = importlib.util.module_from_spec(spec)
sys.modules['trajectory'] = module
reply = os.dup(1)
os.dup2(2, 1)
exec(compile(source.read_bytes(), str(source), 'exec'), module.__dict__)
plan = module.plan(case)
if type(plan) is not dict or set(plan) != {'choice', 'trim', 'speed'}:
    raise ValueError('plan keys')
if any(type(v) is not list or any(type(i) is not int for i in v)
       for v in plan.values()):
    raise ValueError('expected lists of native integers')
payload = json.dumps(plan).encode()
if len(payload) > 32768:
    raise ValueError('oversized response')
with os.fdopen(reply, 'wb') as stream:
    stream.write(payload)
