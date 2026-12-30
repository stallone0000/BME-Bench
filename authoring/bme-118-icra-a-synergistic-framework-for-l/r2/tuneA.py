import sys,numpy as np
sys.path[:0]=['/workspace','/tests']
from wbc.control_node import Controller
from wbc.cosserat import CosseratRobot
from wbc.runtime import Firmware, RATE, LIMIT
import plant
fw=Firmware()
for i in [11,9,1]:
    plant.SEED=533446587
    for wt,limit,jerk,horizon in [(32,.55,24,4),(35,.48,16,5),(40,.45,12,5),(32,.4,24,5),(34,.55,10,5)]:
        exec('class C(Controller):\n'+open('/solution/control_node.inc').read().replace('from .runtime','from wbc.runtime').replace("H = 5","H = "+str(horizon)).replace('32*',str(wt)+'*').replace('.55-v',str(limit)+'-v').replace('.55+v',str(limit)+'+v').replace('24*diff',str(jerk)+'*diff'))
        r=CosseratRobot.real()
        ctrl=C(r)
        def call(f):
            body=f.prior+r.observe(f)
            d=fw.drive(f,body)
            return body,d,ctrl.forward(f,body)
        s,p=plant.simulate(i,call)
        print(i,wt,limit,jerk,np.round(np.sqrt(s.mean(0)),4),np.round(p,3),np.argmax(s[:,5])+18,flush=True)
