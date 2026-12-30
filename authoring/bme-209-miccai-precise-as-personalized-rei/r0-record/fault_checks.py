from pathlib import Path
import numpy as np
import torch
from tempfile import TemporaryDirectory
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
from verify import scenario, trusted_reader, read, evaluate, SEED

torch.manual_seed(0)
torch.set_num_threads(2)
x = scenario(0,SEED)
oracle = read(trusted_reader(),x['bank'])
logits = load_reader(Reader).predict(x['bank'])
exam = Exam(x,logits)
joint = exam.joint()
p = exam.policy(joint)
slots = np.concatenate([s for s,_ in exam.paths])
grade = logits[tuple(slots.T)].argmax(1)
post = joint.sum(3)/joint.sum((2,3))[:,:,None]
above = lambda y,th: post[:,:,y].max(1)>th
bad = [('immediate referral',0,5),('no usable evidence',5,0),('repeated slot',1,1)]
for name,flag in [('miss guard',(grade<2)&above(2,.16)),('overcall guard',(grade==2)&above(0,.20))]:
    choices=np.flatnonzero(flag & (slots!=4).any(1))
    assert len(choices)>0
    bad.append((name,choices[-1],0))
parent,slot,allowed=exam.edges[3]
idx=np.flatnonzero(~allowed)[0]
bad.append(('time cap',321+parent[idx],1+slot[idx]))
with TemporaryDirectory() as scratch:
    file=Path(scratch)/'res'
    def write(a,b,c):
        np.concatenate([ar.astype('<f8').ravel() for ar in (a,b,c)]).tofile(file)
    write(logits,joint,p)
    print('clean',evaluate(x,oracle,file))
    def reject(reason):
        try:
            evaluate(x,oracle,file)
        except ValueError as err:
            assert str(err)==reason,(reason,err)
            print('rejected',reason)
        else:
            raise RuntimeError(reason)
    for name,row,col in bad:
        alt=p.copy()
        alt[row]=np.eye(6)[col]
        write(logits,joint,alt)
        reject(name)
    write(logits[...,::-1],joint,p)
    reject('logits')
    write(logits,joint.swapaxes(2,3),p)
    reject('joint law')
    write(logits,joint,p*.99)
    reject('row normalization')
    write(logits,joint,p*np.nan)
    reject('nonfinite')
