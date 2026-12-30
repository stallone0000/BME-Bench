"""Interface check only. No numerical or allocation tests."""
import torch
from att_mil import MultiModal_Mixed_Attention_MIL

with torch.inference_mode():
    torch.manual_seed(43)
    dims=[11,128,768,4]
    net=MultiModal_Mixed_Attention_MIL(dims,4,z_dim=12,hidden_dim=24,temperature=.7).double().eval()
    pairs=torch.arange(8).reshape(-1,2)
    mask=torch.ones(8,4,dtype=torch.bool)
    mask[2:6,1]=False
    x=[torch.rand(8,d,dtype=torch.double)*mask[:,j,None] for j,d in enumerate(dims)]
    x[0][:]=torch.tensor([[0,1,.3,.4,0,1,0,2,0,0,1]],dtype=torch.double)
    x[-1]=x[-1].round()
    t=torch.arange(1,9,dtype=torch.double)*4
    y=torch.tensor([0,0,1,1,1,1,0,0],dtype=torch.double)
    a=net.audit(x,mask,t,torch.ones_like(t),y)
    assert a.shape==(8,4,12) and a.dtype==torch.float64
    net.review=(a.clone(),mask.clone(),torch.zeros(2,4,12,dtype=torch.double))
    b=net.allocate(a,mask,pairs)
    assert b.shape==(4,) and b.dtype==torch.int64
    print("Interface OK")
