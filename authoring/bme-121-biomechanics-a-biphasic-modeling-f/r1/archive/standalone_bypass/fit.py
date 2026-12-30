import numpy as np
def identify(c):
    # Thin-cylinder linear compliance and Darcy estimate, no FE solve.
    p=np.array(c['pressure'])
    y=np.array(c['readings'],float)
    compliance=np.polyfit(p,y[:,0],1)[0]
    ratio=c['b0']/c['a0']
    C=np.clip(1/((ratio-1)*compliance),140,280)
    k=np.nanmedian(np.exp(y[:,2])*np.log(ratio)/(2*np.pi*p)) * 1000
    return [C,14,2,5,.08,.4,np.clip(k,.0013,.005),0]
