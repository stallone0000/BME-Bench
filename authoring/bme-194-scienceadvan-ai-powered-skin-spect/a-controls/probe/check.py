from inverse import evaluate
import numpy as np
from phantoms import _apply_psf_forward, generate_scan, REGIMES
rng = np.random.default_rng(2026)
for n,cfg in REGIMES:
    scan = generate_scan(5609,cfg)
    o = scan['optics']
    h,w = o['mask'].shape
    shift = o['track']
    turn = float(o['turn'])
    gain = scan['white']*scan['G_true']*(1-o['retention'])
    data = scan['raw']-scan['dark_2d'][:,None]
    weight = 1/o['sd']*(scan['raw'] < 1023)
    psf = np.stack([o['psf'],o['back_psf']])
    def loss(im,u,a=0.):
        gr=np.zeros_like(im)
        dm=np.zeros(w)
        lamp = np.zeros((w,100))
        obj = evaluate(h,w,turn,9.,im,u,gain*np.exp(a),data,weight,psf,o['retention'],gr,dm,lamp)
        return obj,gr,dm,lamp
    image=scan['R_true']
    f,g,m,L=loss(image,shift)
    q=image.copy()
    y,x=np.mgrid[:h,:w]
    v=(y+shift).clip(0,h-1)
    i=v.astype(int)
    q[h:] = (1-(v-i)[...,None])*image[h+i,x]+(v-i)[...,None]*image[h+(i+1).clip(0,h-1),x]
    signal=np.concatenate([_apply_psf_forward(p,im) for p,im in zip(psf,np.split(q,2))])*gain
    for x in range(1,w): signal[:h,x]+=o['retention']*signal[:h,x-1]
    signal[h:,-1]+=o['retention']*turn*signal[:h,-1]
    for x in reversed(range(w-1)):signal[h:,x]+=o['retention']*signal[h:,x+1]
    e2=((signal-data)*weight)**2
    cpu=(.5*e2/(1+e2/81)).sum()
    assert abs(cpu/f-1)<1e-10
    for tissue in [True,False]:
        di=rng.normal(size=image.shape)*.05*tissue
        du=rng.normal(size=shift.shape)*(not tissue)
        step=1e-6
        numeric=(loss(image+di*step,shift+du*step)[0]-loss(image-di*step,shift-du*step)[0])/(2*step)
        exact=(g*di).sum()+m@du
        print(n, 'tissue' if tissue else 'shift', cpu/f-1,numeric/exact-1)
        assert abs(numeric/exact-1)<1e-5
    dl=rng.normal(size=(w,100))
    numeric=(loss(image,shift,dl*step)[0]-loss(image,shift,-dl*step)[0])/(2*step)
    exact=(L*dl).sum()
    print(n,'gain',numeric/exact-1)
    assert abs(numeric/exact-1)<1e-5
