import numpy as np
from scipy.optimize import least_squares

def recover_input(data):
    t=np.arange(data['panel'].shape[-1])*data['dt']
    def gamma(x):
        z=np.maximum(x,0)
        return z**3*np.exp(-z)
    def model(x):
        start,width,gap,share=x
        y=gamma((t-start)/width)+share*gamma((t-start-gap)/(1.62*width))
        return y/y.max()
    out=[]
    for rows in data['panel']:
        template=np.median(rows,0)
        for _ in range(3):
            distance=np.minimum((rows-template)**2,.012).sum(-1)
            clean=rows[distance<max(.045,1.6*np.median(distance))]
            if len(clean)==0: clean=rows
            template=np.median(clean,0)
        init=[4,np.clip((t[template.argmax()]-4)/3,.8,2.2),10,.2]
        fit=least_squares(lambda x:model(x)-template,init,bounds=([3,.8,7,.05],[5,2.2,13,.4]),
                          loss='soft_l1',f_scale=.006)
        out.append(model(fit.x))
    return np.array(out)
