import numpy as np


def calibrate(tokens):
    r,g,b = (-1000*tokens).transpose(3,0,1,2)
    x = g-.5*(r+b)
    card = x[:,[0,5]].mean((1,2))
    x = x[:,1:5]-card[:,None,None]
    x -= np.median(x,0)
    return np.stack([np.clip(x,-50,50),np.ones_like(x)],axis=3)
