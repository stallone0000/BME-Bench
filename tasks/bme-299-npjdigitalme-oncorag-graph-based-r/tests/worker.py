import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, '/opt/clinical')
from graph import retrieve
from reranker import GraphReranker
from contextlib import redirect_stdout

model = GraphReranker()
src = Path('/workspace/reranker.py').read_text()
base = Path('/opt/clinical/reranker.py').read_text().split('    def reconcile(')[0]
if not src.startswith(base):
    raise ValueError('Preserve the supplied class through _propagate')
namespace = {}
with redirect_stdout(sys.stderr):
    exec(compile(src, 'reranker.py', 'exec'), namespace)
    solve = namespace['GraphReranker'].reconcile
for line in sys.stdin:
    with redirect_stdout(sys.stderr):
        case = retrieve(json.loads(line), model)
        p, y = solve(namespace['GraphReranker'](), case)
    print(json.dumps([np.asarray(p).tolist(),np.asarray(y).tolist()],allow_nan=False), flush=True)
