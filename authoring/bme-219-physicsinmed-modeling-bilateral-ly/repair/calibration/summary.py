import numpy as np,sys
d=np.loadtxt('/out/'+sys.argv[1]+'.tsv')
pooled=np.array([.159,.162,.151,1.378,.58])
regime=np.array([.194,.187,.178,1.44,.741])
print(d.shape,len(np.unique(d[:,0]*40+d[:,1])))
np.set_printoptions(precision=2,suppress=True)
for bath in (11,12,13,14,15,16,17,18,19):
    for risk in np.arange(.36,.405,.005)*bath:
        score=(d[:,5:]/pooled)@np.array([1/3,1/3,1/3,bath,risk])
        order=np.argsort(score)
        _,ix=np.unique(d[order,0]*40+d[order,1],return_index=True)
        x=d[order[ix],5:].reshape(12,40,5).mean(1)
        h=100*(1-x.mean(0)/pooled)
        if 17.7<h[4]<20:print(bath,round(risk,2),h,100*(1-x.max(0)/regime))
