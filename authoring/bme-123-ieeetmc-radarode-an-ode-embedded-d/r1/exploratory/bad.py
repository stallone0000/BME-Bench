import phantom
from phantom import *
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
from scipy.signal import find_peaks
for seed,j in [(185612,26),(651433,24)]:
    phantom.SEED=seed
    first=CNNLSTMDecoder().eval()
    second=ECGParameterEstimator().eval()
    for e,(x,q,h,y) in enumerate(session(1,j)):
        a,b,c,r=first(x,q,h,12)
        z=second((a,b,c,r))
        if abs(z[:,0]-y[:,0]).max()>2:
            s,d=y[:,1:].T
            print(j,e,len(r.T),np.round(np.c_[y,z,c],2))
            ps=find_peaks(a.snr,distance=18,height=4)[0]; ps=ps[ps<a.n-90]
            print(np.round(np.c_[ps,a.snr[ps],b.snr[ps[:,None]+np.arange(38,75)].max(1)],1))
