import resource
resource.setrlimit(resource.RLIMIT_AS,(2688*1024**2,)*2)
import json,sys,os
sys.path.insert(0,os.getcwd())
from pipeline import process
for row in sys.stdin.buffer:
    print(json.dumps(process(*json.loads(row)),separators=(',',':')),flush=True)
