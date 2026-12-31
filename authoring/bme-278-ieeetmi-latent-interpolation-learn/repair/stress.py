from probe import *
import flow
exams=[]
for j in (5,7,12,13,14,15):
    d=np.load('/cache/%s.npz'%j)
    exams.append((d['Q'],d['a']))
for opt in sys.argv[1:]:
    res=test(lambda x,q:flow.predict(x,**eval('dict('+opt+')')),exams)
    print(opt)
    print(np.round(res*np.array([1000]*5+[1]),3))
