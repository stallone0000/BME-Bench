import json, torch, numpy as np
from encoder import network, div_100_staged_mu_law
torch.manual_seed(507)
torch.use_deterministic_algorithms(True)
torch.set_num_threads(2)
r = np.random.default_rng(537)
m = network()
opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0)
ab = torch.cos((torch.arange(51)/50+.008)/1.008*torch.pi/2)**2
ab = (ab[1:]/ab[0]).clamp_min(1.e-6)
n = 24
t = np.arange(256)
def rand(lo,hi):
    return r.uniform(lo,hi,(n,1))
def batch():
    cond = r.integers(0,8,(n,1))
    pink = np.fft.irfft(np.fft.rfft(r.normal(size=(n,len(t))))/(1+np.arange(129))**.85)
    x = pink*rand(40,160)+rand(3,18)*np.sin(t*rand(.18,.43)+rand(0,6))
    x += (cond%4)*rand(1,3)*np.cos(t*rand(.04,.15)+rand(0,6))
    for i in range(2):
        w = (t-rand(0,256))/rand(1.5,5)
        x += rand(-90,90)*(np.exp(-.5*w*w)-.4*np.exp(-.06*(w-5)**2))
    return torch.tensor(div_100_staged_mu_law(x),dtype=torch.float32)[:,None], torch.tensor(cond)
losses=[]
for i in range(1200):
    x,c = batch()
    steps=torch.randint(0,50,(n,1))
    a = ab[steps,None].sqrt()
    b = (1-ab[steps,None]).sqrt()
    eps=torch.randn_like(x)
    v=m(a*x+b*eps,steps,c)
    loss=(v-(a*eps-b*x)).square().mean()
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
    opt.step()
    losses.append(loss.item())
    if i%100==99:
        print(i+1,np.mean(losses[-100:]),flush=True)
open('weights.json','w').write(json.dumps({k:v.tolist() for k,v in m.state_dict().items()},separators=(',',':'))+'\n')
