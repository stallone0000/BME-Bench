from probe import *
import flow
exams=[]
for j in range(12):
    d=np.load('/cache/%s.npz'%j)
    exams.append((d['Q'],d['a']))
for opt in sys.argv[1:]:
    t=time.time()
    res=test(lambda x,q:flow.predict(x,**eval('dict('+opt+')')),exams)
    print(opt, time.time()-t)
    print(np.round(res.mean(0)*1000,3),np.round(res[5]*1000,3))
