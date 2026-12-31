import sys
sys.path.insert(0,'/workspace')
import torch
from model import Fusion
torch.manual_seed(241)
for T in (7,104,112,120,128):
    h=torch.randn(2,2*T,120)
    pred=Fusion()(h)
    for t in range(T):
        idx=list(range(t))+list(range(T+t+1,2*T))
        weights=torch.tensor([-2.6*(abs(i%T-t)-1) for i in idx]).softmax(0)
        target=(1+int(0<t<T-1))*(weights@h[:,idx])
        torch.testing.assert_close(pred[:,t],target,rtol=1e-5,atol=3e-6)
    print('all positions OK',T)
