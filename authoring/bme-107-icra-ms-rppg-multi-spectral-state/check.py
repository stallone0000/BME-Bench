from reader import *
import time
torch.set_num_threads(1)
s=torch.load('/models/MRNIRP_MSMamba.pth',weights_only=True,map_location='cpu')
s={k.removeprefix("module.").replace('mamba','ssm'):v for k,v in s.items()}
m=Reader().eval()
m.load_state_dict(s)
with open('/port/calibration.bin','wb') as f:
 for k,v in m.state_dict().items():
  v.numpy().tofile(f)
rng=np.random.default_rng(333)
t=np.arange(160)/30
for rate in (55,76,90,110,130,160):
 p=2*np.pi*rate/60*t
 u=np.sin(p)+.18*np.sin(2*p-.2)
 x=np.exp(-u[:,None,None,None]*np.array([.002,.007,.003,.001])*rng.uniform(.6,1.4,(16,16,1)))
 def prep(x):return torch.tensor(diff_normalize_data(x)).permute(0,3,1,2)[None]
 start=time.time()
 with torch.inference_mode():
  y=m(prep(x[...,:3]),prep(x[...,3:]))[0].numpy()
 print(rate,time.time()-start,np.corrcoef(y[:-1],np.diff(u))[0,1], np.argmax(abs(np.fft.rfft((y-y.mean())*np.hanning(160),1800))[40:200])+40,y.std())
