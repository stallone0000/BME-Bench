import sys,torch,numpy as np
sys.path[:0]=['/workspace','/tests']
from registration import VecInt
from phantom import pair
from metrics import score
for i in map(int,sys.argv[1:]):
 imgs,s,m,r=pair(i)
 model=VecInt(imgs[0].shape,7)
 v=model.estimate(*[torch.tensor(im)[None,None] for im in imgs],tuple(s))/torch.tensor(s,dtype=torch.float32)[None,:,None,None,None]
 print(i,score(i,model(torch.cat([v,-v])).numpy().astype(float),r,m,s)[0],flush=True)
