from instrument import *
from phantom import sample
m=Instrument(800)
for i in range(12):
    x,args=sample(m,i,4141)
    a=args[0].reshape(-1,800)
    b=np.where(np.isnan(a))[1].reshape(len(a),-1)
    f=np.fft.rfftfreq(800,.005)
    phase=np.outer(np.arange(800),f[(f>75)|(f<.5)])*(2*np.pi/200)
    stop=np.column_stack([np.cos(phase), np.sin(phase[:,1:-1])])/20
    s=np.linalg.svd(stop[b],compute_uv=False)
    print(i,np.percentile(s[:,-1],[0,10,50,100]),flush=True)
