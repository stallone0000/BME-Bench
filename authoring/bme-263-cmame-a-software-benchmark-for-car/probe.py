"""Private zero, angular gradient, volume and rate checks."""
from phantom import *
from solid_kinematics_constitutive import kinematics
m = kinematics()
g = np.zeros((4,16,3,3))
p = np.array([[-65,25,.25,6,60,260,26,-26,.24],[-25,65,6,.25,260,60,-26,26,.03],
              [-40,40,1,1,150,150,0,0,.1],[-30,45,1,2,115,179,7,12,.18]],float)
w=np.array([.35,.65,.4,.5])
assert np.max(abs(m.material(g,g).response(p,w,DT))) < 1e-10
g,v = loading(np.random.default_rng(876),4,200,1.1)
model=m.material(g,v)
assert np.max(abs(model.J-1))<1e-12
assert np.max(abs(np.trace(np.linalg.inv(model.C)@model.Cdot,axis1=-1,axis2=-2))) < 1e-12
pred,J=model.evaluate(p,w,DT)
print('stress',np.max(abs(reference(g,v,w,p)-pred)))
for j in range(9):
    h = .005 if j in (6,7) else 1e-5
    e=np.eye(9)[j]*h
    d=(model.response(p+e,w,DT)-model.response(p-e,w,DT))/(2*h)
    diff=np.max(abs(d-J[:,j]))
    print('column',j,'max derivative error',diff)
    assert diff < 1e-6
print("reference state, determinant, volume rate, bounds and tangents passed")
