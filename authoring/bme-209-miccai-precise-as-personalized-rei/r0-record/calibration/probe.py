from afa.reader import *
torch.set_num_threads(2)
m=load_reader()
def mask(idx):
    flag=F.pad(idx,(1,0),value=False)
    return (flag[:,:,None]|~flag[:,None,:])[:,None]
m.attention_mask=mask
with torch.no_grad():
 x=torch.eye(4).repeat_interleave(10,1)*.18+.5
 s=torch.zeros(4,4,40)
 for i in range(4):
    s[:,i]=x
    print(m(s,(s==0).all(2))[0])
    s.zero_()
 print(m(x[:,None].expand(-1,4,-1),torch.zeros(4,4,dtype=torch.bool))[0])
