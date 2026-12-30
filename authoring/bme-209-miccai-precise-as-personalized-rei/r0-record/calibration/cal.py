import time
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
import numpy as np
from phantoms import scenario
m=load_reader(Reader)
import os
for i in range(12):
 start=time.monotonic()
 data=scenario(i,int(__import__("os").environ.get("SEED",2130)))
 e=Exam(data,m.predict(data['bank']))
 b=e.joint()
 if os.getenv("SHORT"):
    code=open("/workspace/afa/exam.py").read().replace("depth = 4","depth = 2")
    cls={}
    cls.update({"__name__":"afa.exam","__package__":"afa"});exec(code,cls)
    e=cls["Exam"](data,e.logits)
    b=e.joint()
 p=e.policy(b)
 a,r,_=e.losses(b)
 live=[np.ones(1)]
 for d,(par,j,_) in enumerate(e.edges):
    live.append(np.repeat(live[-1][par]*p[sum(map(len,live[:-1]))+par,j+1],5))
 v=(np.concatenate(live)[:,None]*(p[:,0,None]*a + p[:,5,None]*r)).sum(0).reshape(3,4)
 print(i,round(time.monotonic()-start,3),v.max(0).round(4),v.argmax(0),flush=True)
