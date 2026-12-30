import sys,numpy as np
sys.path[:0]=['/workspace','/tests']
from wbc.control_node import Controller
from wbc.cosserat import CosseratRobot
from wbc.runtime import Firmware, RATE, LIMIT
import plant
fw=Firmware()
for i in [11,9,1,7]:
    plant.SEED=533446587
    for wt,limit,jerk in [(32,.55,24),(46,.55,24),(60,.55,24),(45,.48,20),(40,.6,24)]:
        exec('class C(Controller):\n'+open('/solution/control_node.inc').read().replace('from .runtime','from wbc.runtime').replace('32*',str(wt)+'*').replace('.55-v',str(limit)+'-v').replace('.55+v',str(limit)+'+v').replace('24*diff',str(jerk)+'*diff'))
        r=CosseratRobot.real()
        ctrl=C(r)
        def call(f):
            body=f.prior+r.observe(f)
            d=fw.drive(f,body)
            return body,d,ctrl.forward(f,body)
        s,p=plant.simulate(i,call)
        print(i,wt,limit,jerk,np.round(np.sqrt(s.mean(0)),4),np.round(p,3),np.argmax(s[:,5])+18,flush=True)
