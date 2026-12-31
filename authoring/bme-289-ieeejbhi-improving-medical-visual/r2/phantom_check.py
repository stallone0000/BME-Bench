"""Independent reconstruction of exposure units and detector targets on dev."""
import inspect, sys
sys.path.insert(0,'/tests')
import phantom as ph
import numpy as np

src=inspect.getsource(ph.generate_site)
# Record latent quantities in a private copy for this audit only.
src=src.replace('packets.append({','packets.append({"truth":(mode,g,b,motion,drift,t_p,r_p,r_mask,cur_mask,clutter,dx_pkt,dy_pkt),')
ns=vars(ph).copy()
exec(src,ns)
def raster(p):
    y,x=np.mgrid[:64,:64]
    x0,y0,w,h,theta,a=p.T[:,:,None,None]
    x,y=x-x0,y-y0
    c,s=np.cos(theta),np.sin(theta)
    return a*np.exp(-((x*c+y*s)**2/w**2+(y*c-x*s)**2/h**2)/2)
for r,name in enumerate(ph.REGIMES):
    site=ns['generate_site'](r,0)
    signs=[]
    for pkt in site['packets']:
        mode,g,b,motion,drift,t_p,r_p,rm,cm,n,dx,dy=pkt['truth']
        assert 24<=mode.sum()<=40
        assert (cm.sum(1)>=2).all() and np.any(~cm & rm)
        assert len(np.unique(np.sign(b)))==1 and np.all((abs(b)>=.35)&(abs(b)<=.9))
        signs.append(int(np.sign(b[0,0,0])))
        assert .7<=g.min()<=.86 and 1.14<=g.max()<=1.3
        dirs=[]
        for z in (0,1):
            mask=mode==z
            for q in [g,b,motion,dx,dy]:
                assert np.all(q[mask]==q[mask][0])
            u,v=np.array([dx[mask][0,0],dy[mask][0,0]]),motion[mask][0]
            assert 4<=np.linalg.norm(u)<=8 and 2.5<=np.linalg.norm(v)<=3.75
            dirs.append(u/np.linalg.norm(u))
            assert abs(dirs[-1]@v/np.linalg.norm(v))<=np.cos(.82)
        assert dirs[0]@dirs[1]<=-np.cos(.58)
        for i in (0,17,51):
            sharp=raster(t_p[i])
            np.testing.assert_allclose(pkt['T'][i],sharp.reshape(4,-1),rtol=1e-11,atol=1e-14)
            assert sharp.sum((1,2)).max()<=27.5000001
            assert np.array_equal(sharp.sum((1,2))>0,cm[i])
            offset=np.r_[motion[i],0.,0.,0.,0.]
            live=(raster(t_p[i]+offset)+raster(t_p[i]-offset)).sum(0)*.5
            prior=raster(r_p[i])[rm[i]].sum(0)
            image=g[i]*live+b[i]*prior+1.25*n[i]
            np.testing.assert_allclose(pkt['images'][i],image,atol=3e-8,rtol=1e-7)
    assert min(signs)<0<max(signs)
    print(name,'4 program pairs, sharp targets and pulse sums verified, signs',signs)
