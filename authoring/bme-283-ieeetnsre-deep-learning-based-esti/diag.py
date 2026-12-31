from phantom import *
from pipeline import run
for i in [0,2,6,8]:
    for j in range(4):
        data,(ts,f)=trial(810374,i,j)
        tm,est=run(*data)
        err = est[:,0]/est.sum(1)-f[:,0]/f.sum(1)
        k=np.where(f.min(1)>=.04)[0]
        print(i,j,*np.round([abs(err).mean(), (err[k]**2).mean()**.5,abs(err).max(),np.mean(abs(np.diff(err)))],5), np.round(np.percentile(abs(err[k]),[25,50,90,97,100]),3),np.argmax(abs(err)))
