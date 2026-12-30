import numpy as np

def predict(p):
    eeg=p['eeg']
    scores=[]
    for i in range(6):
        x=eeg[:,:,:,40+i*p['isi']:240+i*p['isi']]
        scores.append(np.einsum('rnct,dct->rnd',x,p['h'])/(p['h']**2).sum((1,2)))
    f=np.stack(scores,axis=2).transpose(1,0,2,3)
    m=np.median(f.reshape(len(f),-1,8),axis=1)
    return (np.full(f.shape[:3],1/6),np.repeat(m[:,None],6,axis=1))
