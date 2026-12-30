import sys
sys.path[:0]=['/workspace','/tests']
import generator as g
g.MASTER_SEED=int(sys.argv[1])
import inference as i
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
c,t,_=g.generate_study(int(sys.argv[2])-1,int(sys.argv[3]))
f=i.flow.fit(c)
print('truth',t['q'],c['cal'],c['time'][0],f.ends[:,:-3] @ (1/t['q'][:-3]))
orig=i.flow.Transport.update
def log(model,*args):
    orig(model,*args)
    print(model.params(),np.argmax(model.ends@model.p),np.max(model.ends@model.p))
i.flow.Transport.update=log
s=i.predict_sequence(c)
