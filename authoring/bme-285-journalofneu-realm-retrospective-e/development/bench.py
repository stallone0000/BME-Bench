from core.encoder import Encoder
import torch,time,numpy as np
torch.set_num_threads(2)
m=Encoder.load()
for i in range(3):
 d=np.random.default_rng(i).normal(size=(6,500,96))
 start=time.monotonic()
 q=m.embed(d)
 print(time.monotonic()-start,q.std(),flush=True)
