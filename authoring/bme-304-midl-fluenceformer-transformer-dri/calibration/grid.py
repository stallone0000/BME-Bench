import time,sys
import numpy as np
from phantom import phantom
from measure import measure
from predict import predict_patient_9_fluences
from predict_save import recover
from baseline import recover as baseline
start=time.monotonic()
out=[]
for i in range(int(sys.argv[1])):
    args,f,t=phantom(831012+i,i%12)
    p=predict_patient_9_fluences(args[6],args[5])
    out.append([measure(args,f,t,fun(*args[:6],p,*args[7:])) for fun in (baseline,recover)])
for s in np.array(out).transpose(1,0,2)*1000:
    v=s.reshape(-1,12,8).mean(0)
    print(np.round(v,3))
    print('mean',s.mean(0),'worst-reg',v.max(0),'max',s.max(0),time.monotonic()-start)
