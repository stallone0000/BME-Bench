"""Workspace adapter. One request at a time. No workload or target access required."""
import sys, json, copy, contextlib, io, importlib.util
from pathlib import Path
import torch

sys.path.insert(0, '/workspace')
torch.set_num_threads(1)
from relation import RelationExtractor
from reader import materialize
from rewards import compute_reward


def clean(module):
    spec = importlib.util.spec_from_file_location('fixed_'+module,'/opt/reader/'+module+'.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def checked(fn, *args):
    snapshot = copy.deepcopy(args)
    value = fn(*args)
    if args != snapshot:
        raise ValueError('input mutation')
    return value


def audit(h,r):
    counts = checked(compute_reward,h,r,'audit')
    if type(counts) is not list or len(counts)!=3 or any(type(i) is not int for i in counts):
        raise ValueError('expected integer mass triple')
    return counts


def decode(doc):
    rows = checked(model.decode,doc)
    if type(rows) is not list or len(rows)!=16:
        raise ValueError('expected 16 replicas')
    counts = []
    refs = [materialize(s) for s in doc['sentences']]
    for row in rows:
        if type(row) is not list or len(row)!=len(refs):
            raise ValueError('expected one graph per field')
        marks = []
        for s,x,r in zip(doc['sentences'],row,refs):
            if type(x) is not list or len(x)!=len(s['groups']) or any(type(i) is not int for i in x):
                raise ValueError('expected integer choices')
            marks.append(audit(materialize(s,x),r))
        counts.append(marks)
    return rows,counts


model = RelationExtractor()
for name in ['utils.py','reader.py']:
    if (Path('/workspace')/name).read_bytes() != (Path('/opt/reader')/name).read_bytes():
        raise ValueError('fixed file changed')
head = clean('relation').RelationExtractor()
legacy = clean('rewards').compute_reward
torch.manual_seed(24)
for n in (7,11):
    args = [torch.randn(3,n,d,dtype=torch.float64).tolist() for d in (4,1)]
    if not isinstance(model,torch.nn.Module) or not (head.score(*args)-model.score(*args)).abs().max()<1e-12:
        raise ValueError('scoring head changed')

for line in sys.stdin:
    op, arg = json.loads(line)
    with contextlib.redirect_stdout(io.StringIO()) as out:
        if op=='legacy':
            for level in ('simple','partial','complete','all'):
                if checked(compute_reward,*arg,level)!=legacy(*arg,level):
                    raise ValueError('legacy reward changed')
            answer = True
        elif op=='audit':
            answer = audit(*arg)
        else:
            answer = decode(arg)
    if out.getvalue():
        raise ValueError('unexpected stdout')
    print(json.dumps(answer,allow_nan=False),flush=True)
