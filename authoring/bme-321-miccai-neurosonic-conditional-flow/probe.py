import torch,numpy as np,bank
from phantom import record
from score import rms
torch.manual_seed(0)
torch.set_num_threads(1)
net=bank.load()
p,g,_=record(3847,0,256)
x=g**(1/1.6)
calls=[]
hook=net.model.register_forward_hook(lambda module,args,res:calls.append(float(args[2][0])))
y=bank.render(net,x,p["noise"])
hook.remove()
print("forward count",len(calls),"times",calls)
print("parameters",sum(t.numel() for t in net.parameters()))
print("RMS reconstruction",rms(y-g))
print("RMS error, permuted inputs",rms(bank.render(net,x[::-1],p["noise"])-g))
print("RMS output change from reversing initial state",rms(bank.render(net,x,-p["noise"])-y))
net.steps=2
print("RMS change with single interval",rms(bank.render(net,x,p["noise"])-y))
