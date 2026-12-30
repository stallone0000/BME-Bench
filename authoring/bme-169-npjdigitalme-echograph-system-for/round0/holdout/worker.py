import sys
import json
sys.path.insert(0,'/workspace')
from relation import RelationExtractor
from reader import materialize
from rewards import compute_reward
import torch
torch.set_num_threads(1)
torch.manual_seed(0)
model = RelationExtractor()
for line in sys.stdin:
    doc = json.loads(line)
    decoded = model.decode(doc)
    if type(decoded) is not list or len(decoded)!=16:
        raise ValueError('expected 16 replicas')
    counts = []
    for row in decoded:
        if type(row) is not list or len(row)!=len(doc['sentences']):
            raise ValueError('expected one graph per field')
        marks = []
        for s,x in zip(doc['sentences'],row):
            if type(x) is not list or len(x)!=len(s['groups']) or any(type(i) is not int for i in x):
                raise ValueError('expected integer choices')
            audit = compute_reward(materialize(s,x),materialize(s),'audit')
            if type(audit) is not list or len(audit)!=3 or any(type(i) is not int for i in audit):
                raise ValueError('expected integer mass triple')
            marks.append(audit)
        counts.append(marks)
    print(json.dumps((decoded,counts),allow_nan=False),flush=True)
