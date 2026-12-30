import os
import hashlib
import resource
import subprocess
import tempfile
from pathlib import Path
import numpy as np

workspace = Path('/workspace')
data = Path('/tests/data')
lo = np.array([1]*4+[.10]*2+[1.18]*2+[.025]*2)
hi = np.array([4]*4+[.72]*2+[1.98]*2+[.36]*2)
mean_limit = np.array([.01405,.00205,.000955,.00121,.00271,.00720])
worst_limit = np.array([.0256,.00575,.00270,.00378,.00685,.01375])
axes = ['tissue','interface','impulse','moment','velocity','deformation']

def require(ok, message):
    if not ok:
        raise ValueError(message)

def compile_submission(root):
    (root/'core').mkdir()
    for line in Path('fixed.sha256').read_text().splitlines():
        digest,name=line.split()
        source=(workspace/name).read_bytes()
        require(hashlib.sha256(source).hexdigest()==digest,'fixed file changed '+name)
        (root/name).write_bytes(source)
    for name in ('core/constitutive_models.h','core/mpm_rigid_contact.h','identify.cpp'):
        path=workspace/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<=262144,name)
        (root/name).write_bytes(path.read_bytes())
    (root/'observer.cpp').write_bytes(Path('observer.cpp').read_bytes())
    os.chmod(root,0o755)
    subprocess.run(['/bin/sh','build.sh'],cwd=root,check=True,timeout=160,
                   env={'PATH':'/usr/bin:/bin','LC_ALL':'C'})
    jail=root/'run'
    jail.mkdir()
    (root/'bench').rename(jail/'bench')
    return jail

def launch(jail, text, *args):
    def child():
        os.chroot(jail)
        os.chdir('/')
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
        for kind,limit in [(resource.RLIMIT_AS,768<<20),(resource.RLIMIT_FSIZE,2<<20),
                           (resource.RLIMIT_CORE,0)]:
            resource.setrlimit(kind,(limit,limit))
    with tempfile.TemporaryFile() as f, tempfile.TemporaryFile() as err:
        result=subprocess.run(['/bench',*args],preexec_fn=child,env={},input=text,
                              stdout=f,stderr=err,timeout=30)
        if result.returncode:
            err.seek(0)
            raise ValueError('solver stopped '+repr(err.read(200)))
        f.seek(0)
        x=np.array(f.read().split(),float)
    require(np.isfinite(x).all(),'nonfinite output')
    return x

def evaluate(jail,i):
    move=(data/f'{i}.move').read_bytes()
    n,m,k=map(int,move.split()[:3])
    saved=np.load(data/f'{i}.npy',allow_pickle=False)
    theta=saved[:10]
    y,nominal=np.split(saved[10:],2)
    def replay(p):
        x=launch(jail,move+(' '.join(map(str,p))+'\n').encode())
        require(x.shape==y.shape,'trace length')
        require(.65<=x[0]<=1<=x[1]<=1.45,'unsafe volume')
        return x
    probe=replay((lo+hi)/2)
    require(np.allclose(probe,nominal,rtol=2e-5,atol=3e-4),'nominal physical trace')
    p=launch(jail,(data/f'{i}.fit').read_bytes(),'fit')
    require(p.shape==(10,) and np.all((lo<=p)&(p<=hi)),'parameter bounds')
    pred=replay(p)
    def parts(x):
        rows=x[2:-n*12].reshape(k,12+3*m)
        wrench=rows[:,:12].reshape(k,2,6)
        F=x[-n*12:].reshape(n,12)[:,3:].reshape(n,3,3)
        return wrench[:,:,:3],wrench[:,:,3:],rows[:,12:],F-np.eye(3)
    def rms(x):
        return np.sqrt(np.mean(x*x))
    e=(p-theta)/(hi-lo)
    scores=np.array([rms(e[:6]),rms(e[6:])]+
                    [rms(a-b)/rms(b) for a,b in zip(parts(pred),parts(y))])
    require(np.isfinite(scores).all(),'invalid score')
    return scores

def report(label,row,bounds):
    failed=','.join(name for name,v,cap in zip(axes,row,bounds) if v>cap)
    print(label,*('%.10g'%x for x in row),failed or 'pass',flush=True)

def main():
    with tempfile.TemporaryDirectory() as tmp:
        jail=compile_submission(Path(tmp))
        rows=[]
        print('case',*axes,'status',flush=True)
        for i in range(12):
            r=evaluate(jail,i)
            report(i,r,worst_limit)
            rows.append(r)
        pool=np.mean(rows,axis=0)
        worst=np.max(rows,axis=0)
        report('mean',pool,mean_limit)
        report('max',worst,worst_limit)
        return np.all(pool<=mean_limit) and np.all(worst<=worst_limit)

if __name__=='__main__':
    try:
        result=main()
    except Exception as error:
        print('invalid submission:',str(error)[:300])
        result=False
    raise SystemExit(0 if result else 1)
