from recorder import *
import time
torch.set_num_threads(2)
m=calibrated()
x=torch.randn(1,19,10,200,requires_grad=True)
for i in range(3):
    t=time.time()
    for j in range(10):
        y=m(x)
        y.square().mean().backward()
    print(time.time()-t,y.std().item(),open('/sys/fs/cgroup/memory.peak').read())
