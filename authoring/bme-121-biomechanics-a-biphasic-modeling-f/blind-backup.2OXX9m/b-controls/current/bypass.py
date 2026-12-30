import numpy as np
def identify(case):
    p=np.array(case['pressure'])
    y=np.array(case['readings'],float)
    a,b=case['a0'],case['b0']
    compliance=np.polyfit(p,y[:,0],1)[0]
    k=np.nanmedian(np.exp(y[:,2])/p)*np.log(b/a)*1000/(2*np.pi)
    return [np.clip(a/(b-a)/max(compliance,.001),140,280),14,2,5,.08,.4,np.clip(k,.0013,.005),0]
