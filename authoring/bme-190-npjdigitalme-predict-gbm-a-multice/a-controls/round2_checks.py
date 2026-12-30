"""Private physics, call-independent reference and gradient tests."""
import ctypes,sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import spline_filter
from pipeline import deposit
import b_metrics as m
from b_phantom_gen import generate_case,REGIME_NAMES
h=np.array([3.,5.,6.])
g=np.zeros((6,6,6,3))
assert m.min_kuhn_tetrahedra_ratio(g,h)==1.
g[2,:,:,0]=3.2
assert m.compute_jacobian_det(g,h).min()>.45 and m.min_kuhn_tetrahedra_ratio(g,h)<0
print('determinant-only false negative detected')
a=np.zeros(g.shape[:3],bool)
a[0,0,0]=a[1,0,0]=a[3,1,4]=True
g[0,0,0],g[1,0,0],g[3,1,4]=[-1,-2,0],[-3,0,0],[1.5,-2.5,3.]
r=m.reference_deposit(a,g,h)
assert r[0,0,0]==2 and r.sum()==3 and (r==.125).sum()==8
np.testing.assert_allclose(deposit(a,g,h),r,atol=1e-14,rtol=0)
x=np.moveaxis(np.indices(a.shape),0,-1)*h
pure=x@Rotation.from_rotvec([.1,.2,.1]).as_matrix()-x
assert np.max(np.abs(m.shape_strain(pure,h,a)))<1e-13
shear=np.zeros_like(x)
shear[...,0]=.2*x[...,1]
assert np.max(np.abs(m.compute_jacobian_det(shear,h)-1))<1e-13
assert np.max(np.abs(m.shape_strain(shear,h,a)))>.09
print('clamping, collisions, eight-way split, rotation invariance and isochoric shear verified')

def gradient():
    rng=np.random.default_rng(3155)
    n=(11,10,9)
    ii=np.ascontiguousarray(np.argwhere(np.ones(n))[::3],dtype='i')
    ii=ii[((ii>=2)&(ii<np.array(n)-2)).all(axis=1)]
    y=rng.random((len(ii),2))
    w=rng.normal(size=(8,3))*.07
    pose=np.column_stack([rng.normal(size=(8,4))*.3,Rotation.from_rotvec(w).as_matrix().reshape(8,9)])
    v=rng.normal(size=(6,*n))*.3
    coeff=np.stack([spline_filter(np.pad(rng.random(n),6,mode='edge'),mode='nearest') for _ in range(2)])
    centre=(np.array(n)-1)*h/2
    loss=ctypes.CDLL('/workspace/preprocessing/interp.so').loss
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    loss.argtypes=[ctypes.c_int]*4+[ctypes.c_double]+[ptr]*3+[np.ctypeslib.ndpointer(dtype=np.int32)]+[ptr]*6
    loss.restype=ctypes.c_double
    def objective(z,p):
        dz,dp=np.zeros_like(z),np.zeros_like(p)
        result=loss(*n,len(ii),.04,h,centre,coeff,ii,y,p,z,dz,dp,np.empty_like(y))
        return result,dz,dp
    val,dz,dp=objective(v,pose)
    for direction in ('anatomy','phase','bias','pose'):
        z,p=np.zeros_like(v),np.zeros_like(pose)
        if direction=='pose':p[:]=rng.normal(size=p.shape)
        elif direction=='phase':z[5]=rng.normal(size=n)
        elif direction=='bias':z[3:5]=rng.normal(size=(2,*n))
        else:z[:3]=rng.normal(size=(3,*n))
        eps=1e-6
        num=(objective(v+eps*z,pose+eps*p)[0]-objective(v-eps*z,pose-eps*p)[0])/(2*eps)
        exact=(dz*z).sum()+(dp*p).sum()
        print(direction,'directional derivative',num,exact)
        np.testing.assert_allclose(num,exact,rtol=1e-6,atol=1e-8)
gradient()
for seed in ((1545331978,) if "confirm_check" in sys.argv else (20495183,472021611,593725217) if "extra" in sys.argv else (684127,965129371)):
    worst=0
    for name in REGIME_NAMES:
        for i in range(40):
            case=generate_case(name,i,seed)
            d=case['inputs']
            h=d['spacing']
            assert h.min()>=3.4 and h.max()<=5.4
            tr=case['truth']
            for key in ['t_pkt','a_pkt','omega']:
                assert abs(tr[key].sum(axis=1)).max()<1e-12
            for key,lo,hi in [('t_pkt',1.4,2.1),('omega',np.deg2rad(2.6),np.deg2rad(4.5))]:
                rms=np.sqrt((tr[key]**2).sum(axis=2).mean(axis=1))
                assert rms.min()>=lo and rms.max()<=hi
            assert abs(tr['a_pkt']).max()<.14
            assert abs(tr['B']).max()<=4
            assert abs(np.gradient(tr['B'],h[0],axis=0)[tr['post0_pos']]).max()<=.56
            f,g=tr['f_true'],tr['g_true']
            q=np.indices(f.shape[:-1])+np.moveaxis(f/h,-1,0)
            worst=max(worst,np.abs(f+m.sample_vector_field_trilinear(g,q)).max())
            assert worst < 1e-7
            for mask in [d['follow']==3,np.isin(d['follow'],[1,3])]:
                assert m.reference_occupancy(mask,f,h).sum()>0
            assert tr['rt_true_mm']<=m.SAFEGUARD_ROUND_TRIP_MM
            assert np.array_equal(d['pre'][0]>0,d['brain'])
        print(seed,name,40,'validated',flush=True)
    print('worst truth forward inverse residual mm',worst)
