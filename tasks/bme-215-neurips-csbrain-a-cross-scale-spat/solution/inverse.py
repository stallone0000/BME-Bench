import torch


def recover(m, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    mask = lost[0].repeat_interleave(200,1)
    data = raw[0].flatten(1)
    obs = ~mask
    nr = mask.sum(0)
    def fit(x):
        err = (data-x)*obs
        return torch.where(obs,data,x-err.sum(0)/nr)
    def synth(v):
        return field @ (torch.fft.irfft(torch.fft.rfft(v)*spectrum)*envelope)
    def adj(x):
        return torch.fft.irfft(torch.fft.rfft((field.T @ x)*envelope)*spectrum)
    var=floor[0]**2
    def precision(x):
        return obs*(x+(obs*x).sum(0)/nr)/var
    def normal(v):
        return v+adj(precision(synth(v)))
    def cg(rhs,n):
        v=torch.zeros_like(rhs)
        r=rhs.clone()
        d=r.clone()
        rr=r.square().sum()
        for j in range(n):
            if rr<1e-7:break
            w=normal(d)
            step=rr/(w*d).sum()
            v+=step*d
            r-=step*w
            new=r.square().sum()
            d=r+(new/rr)*d
            rr=new
        return v
    def project(x):
        return mask*(x-(mask*x).sum(0)/nr)
    def post(g):
        g=project(g)
        return project(synth(cg(adj(g),45)))+var*g
    center=fit(synth(cg(adj(precision(data)),400)))
    def code(x):
        return m(x.view_as(raw))[...,:packet.size(-1)]
    def eval_at(x,p):
        u=x.detach().requires_grad_(True)
        err=code(u)-packet
        scale=.28
        loss=((err/scale).square()+1).log().sum()*scale**2*.5
        penalty=.034
        g=torch.autograd.grad(loss,u)[0]+penalty*p
        val=loss.item()+penalty*.5*((x-center)*p).sum().item()
        return val,g
    x=center
    p=torch.zeros_like(x)
    value,g=eval_at(x,p)
    history=[]
    scale=1.
    for it in range(54):
        q=g.clone()
        alphas=[]
        for s,y,den,r in reversed(history):
            a=(s*q).sum()/den
            alphas.append(a)
            q-=a*y
        z=scale*post(q)
        step=q*scale
        for (s,y,den,r),a in zip(history,reversed(alphas)):
            b=(y*z).sum()/den
            z+=s*(a-b)
            step+=r*(a-b)
        for trial in range(8):
            val,grad=eval_at(x-z,p-step)
            if val<value:break
            step*=.5
            z*=.5
        else: break
        y0=grad-g
        den0=-(y0*z).sum()
        if den0>0:
            history.append((-z,y0,den0,-step))
            if len(history)>15: history.pop(0)
            scale=min(2.,scale*1.12) if trial==0 else scale*(.5**trial)
        p-=step
        x=x-z
        g,value=grad,val
    x=x.view_as(raw)
    return x,code(x)
