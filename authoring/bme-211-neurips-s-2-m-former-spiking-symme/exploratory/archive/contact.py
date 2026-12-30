import sys,hashlib
from pathlib import Path
t=Path(sys.argv[1])
def patch(f,*pairs):
    s=f.read_text()
    for a,b in pairs:
        assert a in s,a
        s=s.replace(a,b)
    f.write_text(s)
e=t/'environment'
patch(e/'receive.py',('mean, state =','mean, healthy, state ='),('        np.save(path','        np.save(path.with_suffix(".health.npy"),healthy,allow_pickle=False)\n        np.save(path'))
patch(e/'circuit.py',('source estimate and','source estimate, contact probabilities and'))
patch(e/'smoke.py',('mean,state =','mean,healthy,state ='))
for f in (t/'solution/receiver.py',Path('a-controls/local.py')):
    patch(f,('return x[:,:8],factor','return x[:,:8],prob[:,:,0].copy(),factor'))
patch(Path('a-controls/decoupled_or_static.sh'),('        a = record[\'lead\'][0]\n',''),('[:,:8,0],None','[:,:8,0],np.full_like(y,record["contact"][1]),None'))
patch(t/'tests/phantom.py',('h *= .075','h *= .25'),('return data,x[:,:8].copy()','return data,x[:,:8].copy(),state==0'))
digest=hashlib.sha256((e/'circuit.py').read_bytes().split(b"    # Editable receiver starts here\n")[0]+(e/'receive.py').read_bytes()).hexdigest()
patch(t/'tests/grade.py',('b5adc43871b65bf74d895fbef9b637d18cdf0ce64db1c87504fe125391dcf2ab',digest),
 ('data,x = case','data,x,clean = case'),("x,data['montage']","x,data['montage'],clean"),('path,x,m)','path,x,m,clean)'),('answer, x, montage','answer, x, montage, healthy, clean'),
 ('    losses = [np.mean(err**2),np.mean(err.reshape(-1,8,8).mean(1)**2),np.mean(np.diff(err,axis=0)**2)]','''    require(healthy.shape==clean.shape and healthy.dtype==np.float64,"health type")
    require(np.all((healthy>=0)&(healthy<=1)),"health range")
    losses = [np.mean((1-healthy[clean])**2),np.mean(healthy[~clean]**2),np.mean(err**2)]'''),
 ('            score = measure','''            aux = path.with_suffix(".health.npy")
            require(aux.is_file() and not aux.is_symlink() and aux.stat().st_size<=8*clean.size+4096,
                    'probability output size')
            healthy = np.load(aux,allow_pickle=False,mmap_mode='r')
            score = measure'''),("mode='r'),x,m)","mode='r'),x,m,healthy,clean)"))
