import time,sys
import numpy as np
from phantom import phantom
from measure import measure
from predict import predict_patient_9_fluences
from predict_save import recover
from baseline import recover as baseline
start=time.monotonic()
for i in range(int(sys.argv[1])):
    args,f,t=phantom(831012+i,i%12)
    p=predict_patient_9_fluences(args[6],args[5])
    for fun in (baseline,recover):
        q=fun(*args[:6],p,*args[7:])
        print(i,fun.__module__,np.round(measure(args,f,t,q)*1000,3),round(time.monotonic()-start,2),flush=True)
