import numpy as np, torch,sys,time
from phantom import build_specs,generate_session
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
def record(spec):
    K,epochs=generate_session(spec)
    dec=CNNLSTMDecoder().eval()
    est=ECGParameterEstimator().eval()
    offset=0
    rows=[]
    with torch.no_grad():
        for ep in epochs:
            obs=est(dec(ep['radar'],ep['quiet'],K.copy(),12))
            rows.append(np.column_stack((ep['truth'], obs, np.full(12,offset),np.full(12,ep['N']))))
            offset+=ep['N']
    return np.vstack(rows)
if __name__=='__main__':
    with ProcessPoolExecutor(2,mp_context=mp.get_context("fork")) as ex:
        for sd in sys.argv[1:]:
            t=time.time()
            data=np.stack(list(ex.map(record,build_specs(int(sd)))))
            np.save('/out/'+sd,data)
            err=5*(data[:,:,3]-data[:,:,0])
            print(sd,'elapsed',time.time()-t, 'R',abs(err).mean(), 'RR',abs(np.diff(err)).mean(), 'Max',np.max(abs(err)), flush=True)
            for i in np.argsort(np.max(abs(err),axis=1))[-8:]:
                print(i,round(abs(err[i]).mean(),3),round(np.max(abs(err[i])),3),flush=True)
