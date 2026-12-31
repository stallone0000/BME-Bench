from pathlib import Path
import sys
t=Path(sys.argv[1])
a=Path(__file__).parent
def edit(p,*changes):
    s=p.read_text()
    for old,new in changes:
        assert old in s,old
        s=s.replace(old,new)
    p.write_text(s)
edit(t/'tests/phantom.py',('np.zeros((B,c), int)','np.zeros((B,c))'),('r.integers(-d,d+1','r.uniform(-d,d'),('    analog = np.take_along_axis(truth.reshape(B,c,T),idx,axis=2).reshape(truth.shape)','''    left = idx.astype(int)
    frac = idx-left
    flat = truth.reshape(B,c,T)
    analog = ((1-frac)*np.take_along_axis(flat,left,axis=2) +
              frac*np.take_along_axis(flat,(left+1).clip(0,T-1),axis=2)).reshape(truth.shape)'''),('bad, trust)','bad, trust, shifts)'))
edit(t/'tests/worker.py',('y, q = Mixer','y, q, h = Mixer'),("('q',q,mask.shape)","('q',q,mask.shape),('h',h,x.shape[:2])"))
edit(t/'tests/check.py',('slope','clock'),('score(route,y,q):','score(route,y,q,h):'),('bad,trust = route','bad,trust,shift = route'),('    operator = Mixer','''    if h.shape!=x.shape[:2] or not np.isfinite(h).all() or np.abs(h).max()>fs//24 or h[:12].any() or h[:,:x.shape[1]*2//3].any():
        raise ValueError('clock')
    operator = Mixer'''),('rms(delta)/rms(dt)','clock'),("y,q = [np.load","y,q,h = [np.load"),("('y','q')","('y','q','h')"),("sessions[i],y,q)","sessions[i],y,q,h)"))
p=t/'tests/check.py'
s=p.read_text()
s=s[:s.index('    delta =')]+'''    eligible = ((~m).sum(-1)>=4)
    eligible[:12] = False
    eligible[:,:x.shape[1]*2//3] = False
    clock = np.minimum(5,1000*np.abs(h.astype(float)-shift)/fs)[eligible].mean()
'''+s[s.index('    folded ='):]
p.write_text(s)
for strong,path in [(False,t/'solution/decoder.py'),(True,a/'a-controls/strong_competent_baseline/decoder.py')]:
    s=path.read_text()
    insert='        s=spec=dct(synchronize()' if strong else '        # Fit the spatial model'
    s=s.replace(insert,'''        # Parabolic sub-sample refinement on the measured cost profile.
        surface='''+('-np.array(votes)' if strong else 'np.array(costs)')+'''
        u=np.argmin(surface,axis=0)
        ix=np.indices(u.shape)
        left,mid,right=[surface[(u+v).clip(0,2*d),ix[0],ix[1]] for v in (-1,0,1)]
        frac=(.5*(left-right)/(left+right-2*mid).clip(1e-10)).clip(-.5,.5)
        lag=delay.astype(float)
        lag[12:,anchor:]+=np.where((u>0)&(u<2*d),frac,0)[12:]
'''+insert)
    s=s.replace('return x.copy(), (~missing).astype(\'f\')','return x.copy(), (~missing).astype(\'f\'), np.zeros((b,c))')
    path.write_text(s.rstrip()+', lag\n')
for p in (t/'environment/frontend.py',a/'a-controls/decoupled_or_static/decoder.py',a/'a-controls/standalone_bypass/decoder.py'):
    p.write_text(p.read_text().rstrip()+', np.zeros(x.shape[:2])\n')
edit(t/'environment/smoke.py',('y, q = Mixer','y, q, h = Mixer'),('    print(', '    assert h.shape == x.shape[:2] and not h.any()\n    print('))
import hashlib
edit(t/'tests/check.py',('0934938848a8c67f812f8f7ab03fe3ceb85a6fa2bf0ba4c6d076f40a047d16ac',hashlib.sha256((t/'environment/frontend.py').read_bytes()).hexdigest()))
