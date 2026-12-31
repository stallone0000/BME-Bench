from probe import *
from models import Volume, SpacedSampler, BETAS
import flow
@torch.no_grad()
def steer(target,it=3):
    model=Volume().eval().to(memory_format=torch.channels_last)
    xt=model.vae_encode(target)
    z=xt*model.net.alpha[-1].sqrt()
    u=target
    idx=torch.zeros(len(u),dtype=torch.long)
    for _ in range(it):
        pair=u.repeat(1,2,1,1).to(memory_format=torch.channels_last)
        eps=model(xt, idx, cond={'c_img':pair})
        alpha=model.net.alpha[0]
        x0=(xt-(1-alpha).sqrt()*eps)/alpha.sqrt()
        u=(u+.85*model.vae_decode(xt-x0)-.85*.25).clamp(0,1)
    return u.repeat(1,2,1,1),z
@torch.no_grad()
def render(anchors,q):
    pred=flow.predict(anchors)
    target=torch.tensor(pred.reshape(-1,1,64,64))
    model=Volume().eval()
    start=time.time()
    pair,z=steer(target)
    t=time.time()
    result=SpacedSampler(BETAS).ddim_sample(model,'cpu',4,len(z),z.shape[1:],dict(c_img=pair),None,1.,x_T=z,clip_denoised=False)
    out=model.vae_decode(result['out']).clamp(0,1).numpy().reshape(pred.shape)
    print('steer engine rms', round(t-start,3),round(time.time()-t,3),np.sqrt(np.mean((out-project(pred))**2)))
    return out
exams=[]
for j in range(12):
    d=np.load('/cache/%s.npz'%j)
    exams.append((d['Q'],d['a']))
show(test(render,exams))
