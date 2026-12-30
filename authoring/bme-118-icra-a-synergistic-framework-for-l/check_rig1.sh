#!/bin/bash
set -euo pipefail
a=$(cd "$(dirname "$0")" && pwd)
id=$(basename "$a")
t=$(dirname "$(dirname "$a")")/tasks/$id
docker run --rm -i --memory=3g --network none --cpus=2 -v "$t/tests:/tests:ro" bmebench-a-$id:r1 python3 -B - <<'PY'
import sys
sys.path.insert(0,'/tests')
import numpy as np
import grade
from phantom import trial
from wbc.runtime import Firmware
from wbc.cosserat import CosseratRobot
from wbc.control_node import Controller
b=np.array([[0.,0.,0.],[0.,0.,10.],[0.,0.,20.]])
assert np.allclose(grade.gap(b,np.array([[3.,0.,5.,2.],[20.,0.,15.,5.]])),[1,15])
assert np.allclose(grade.gap(b,np.array([[0.,0.,22.,4.],[0.,0.,-4.,3.]])),[-2,1])
T,D,S=grade.heat(np.zeros(2),np.zeros(2),np.array([8.,11.]))
assert np.allclose(T,[.18,.18/np.e]) and np.all(D==0) and S==8
T,D,S=grade.heat(np.ones(2),D,np.array([8.,9.]))
assert np.allclose(D,((T-.55)/.45)**2) and np.isclose(S,8-.035)
T2,D2,S2=grade.heat(T,D,np.array([32.,32.]))
assert np.all(T2<T) and np.all(D2>D) and S2<32
fw=Firmware()
q=np.array([-4,2,.2,1,.5,.8,2,.3,.5])
nominal=fw.predict(q)
test=CosseratRobot.real(tip_load=(0.,0.,0.),distributed_load=(0.,0.,0.))
assert np.allclose(test.shape(np.zeros(9))[0,:,2],np.arange(31)*.005)
assert np.allclose(test.shape(np.zeros(9))[0,:,:2],0)
ctrl=Controller(test)
counts=[]
drivers=[]
for i in range(12):
    n,w,a,b,bq,bx,noise,physical,goals,zones,axes=trial(i)
    assert 78<=n<=118 and np.all((a>=.4)&(a<=.8)) and w<=.21
    assert np.all(b[::3]==0) and np.all((b.reshape(3,3)[:,1:]>=.06)&(b.reshape(3,3)[:,1:]<=.27))
    assert np.isfinite(noise[:,-1]).all() and np.isnan(noise).any()
    assert np.allclose(np.linalg.norm(axes,axis=1),1)
    loaded=physical(0,q,np.clip(0,q-b,q+b))
    f=grade.packet(0,q,q,a,w,loaded[10::10],nominal,goals[0],zones[0],bq,bx,axes[0])
    assert np.all(f.goals==goals[0]) and np.all(f.zones==zones[0])
    assert np.allclose(fw.drive(f,loaded),ctrl.firmware.drive(f,loaded,loaded[3::3]))
    drivers.append(np.linalg.norm(fw.drive(f,loaded)-fw.drive(f,nominal)))
    counts.append(n-18)
assert max(drivers)>1e-6
print('interior and endpoint gaps, heating, cooling without dose loss, reference packet, rod, policy and ranges OK')
print('Scored lengths',counts,sum(counts), 'total',sum(counts)+18*len(counts))
PY
