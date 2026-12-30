#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm -i --memory=3g --network none --cpus=2 -v "$t/tests:/tests:ro" bmebench-a-$id:dev python3 -B - <<'PY'
import sys
import numpy as np
sys.path.insert(0,'/tests')
from motion import families, scenario
import ast
source = ast.parse(open("/tests/check.py").read())
exec(compile(ast.Module([x for x in source.body if getattr(x,"name",None)=="gap"],[]),"gap","exec"))
from wbc.runtime import Firmware, Frame
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller
b=np.array([[0.,0.,0.],[0.,0.,10.],[0.,0.,20.]])
assert gap(b,np.array([[3.,0.,5.,2.],[20.,0.,15.,5.]]))==1
assert gap(b,np.array([[0.,0.,22.,4.],[20.,0.,15.,5.]]))==-2
assert gap(b,np.array([[0.,0.,-4.,3.],[0.,0.,17.,2.]]))==-2
fw=Firmware()
q=np.array([-4,2,.2,1,.5,.8,2,.3,.5])
nominal=fw.predict(q)
test=CosseratRobot.real(tip_load=(0.,0.,0.),distributed_load=(0.,0.,0.))
assert np.allclose(test.shape(np.zeros(9))[0,:,2],np.arange(31)*.005)
assert np.allclose(test.shape(np.zeros(9))[0,:,:2],0)
ctrl=Controller(test)
counts=[]
drivers=[]
for j,case in enumerate(families):
    n,w,a,g,b,bq,bx,noise,F,goals,zones=scenario(j)
    rob=CosseratRobot.real(tip_load=(0,0,-w))
    assert 78<=n<=118 and np.all((a>=.4)&(a<=.8)) and w<=.21
    assert np.all((g>=.91)&(g<=1.09)) and np.all(b[::3]==0)
    assert np.all((b[1::3]>=.06)&(b[1::3]<=.27))
    assert np.abs(F).max()<=.2 and np.isfinite(noise[:,-1]).all()
    assert np.max(np.abs(F))>.02 and np.isnan(noise).any()
    loaded=1000*rob.shape(q*.001)[0]
    frame=Frame(0,q,q,a,w,loaded[10::10],nominal,goals[:14],zones[:14],bq,bx)
    assert np.allclose(fw.drive(frame,loaded),ctrl.firmware.drive(frame,loaded,loaded[3::3]))
    drivers.append(np.linalg.norm(fw.drive(frame,loaded)-fw.drive(frame,nominal)))
    counts.append(len(goals)-18)
assert max(drivers)>1e-6
print('segment/endpoint distances, straight unloaded rod, live policy dependence, envelope checks OK')
print('Scored lengths',counts,sum(counts), 'total',sum(counts)+18*len(counts))
PY
