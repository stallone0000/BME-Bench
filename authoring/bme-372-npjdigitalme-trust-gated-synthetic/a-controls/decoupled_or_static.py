import numpy as np
def recover(scalp,fields,subject):
    W = np.linalg.pinv(fields)[:,:2]
    f = np.fft.rfft(W[subject,None]@scalp)
    out = np.zeros((len(scalp),2,2,2,65),complex)
    out[:,:,0,:,8:14] = f[:,:,:,8:14]
    out[:,:,1,:,16:27] = f[:,:,:,16:27]
    return np.fft.irfft(out)


def confidence(train,labels,source):
    from runner import features
    m = features(train)
    w = m[labels==1].mean(0)-m[labels==0].mean(0)
    return 1/(1+np.exp(-features(source)@w))
