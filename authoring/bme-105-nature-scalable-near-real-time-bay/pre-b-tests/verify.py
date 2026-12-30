from pathlib import Path
import os, subprocess, tempfile, time, resource
import numpy as np
from phantoms import case, REGIMES

POOL = np.array([.0435,.0444,.161,.0393])
CEILINGS = {
    5: np.array([.0380,.0475,.1390,.0374]),
    6: np.array([.0538,.0557,.1835,.0365]),
    7: np.array([.0692,.0593,.2700,.0691]),
}

def score(logs, joint, panel, first):
    w = np.exp(logs-max(logs))
    w /= w.sum()
    t = joint.shape[-1]
    e = np.stack([joint[:,:,h*t//3:(h+1)*t//3].mean(axis=2) for h in range(3)],axis=2)
    centered = e - np.einsum('i,ijk->jk', w, e)
    blocks = [e[:,::2]+e[:,1::2], joint[:,1::2].sum(axis=1,keepdims=True),
              centered**2, e[:,:,2:3]-e[:,:,0:1]]
    losses = []
    for block in blocks:
        z = block - np.einsum('i,ijk->jk', w, block)
        scale = max(1e-15, np.einsum('i,ijk,ijk->',w,z,z))
        losses.append(np.mean([np.sum(z[panel[:k]].sum(axis=0)**2)/(k*scale)
                               for k in (first,2*first,4*first)]))
    return np.array(losses)

def require(flag, msg):
    if not flag:
        raise ValueError(msg)

def limits():
    resource.setrlimit(resource.RLIMIT_AS,(2**31,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(32*2**20,)*2)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def check(binary,index):
    data,logs,truth,first = case(index)
    count,b,t = truth.shape
    with tempfile.TemporaryFile() as f:
        proc = subprocess.run([binary], input=data, stdout=f, stderr=subprocess.DEVNULL,
                              timeout=30,preexec_fn=limits,user=65534,group=65534,extra_groups=[])
        require(proc.returncode == 0,'driver failure')
        f.seek(0)
        lines = f.read().splitlines()
    require(len(lines)==count+1,'row count')
    for row in lines[:-1]:
        require(len(row.split())==1+b*t,'draw shape')
    raw = np.array([line.split() for line in lines[:-1]],dtype=float)
    require(np.isfinite(raw).all(),'nonfinite')
    joint = raw[:,1:].reshape(truth.shape)
    require((joint>=-1e-12).all() and (joint<=1+1e-12).all(),'probability bounds')
    require(abs(joint.sum(axis=1)-1).max()<=1e-10,'lost probability')
    err = abs(joint-truth).max()
    ratio = abs(raw[:,0]-logs).max()
    require(err<=2e-9 and ratio<=2e-8,f'joint error {err:.5g}, log error {ratio:.5g}')
    panel = list(map(int,lines[-1].split()))
    require(len(panel)==len(set(panel))==4*first and min(panel)>=0 and max(panel)<count,'invalid panel')
    ceiling = CEILINGS[b//2-1]
    result = score(logs,truth,panel,first)
    print(f'{index:02} penalties', *[f'{x:.9f}' for x in result],
          f'joint {err:.3g} log {ratio:.3g}', 'fails', *np.flatnonzero(result>ceiling),flush=True)
    return result

def main():
    started = time.monotonic()
    workspace = Path('/workspace')
    protected = Path(__file__).with_name('protected.sha256')
    subprocess.run(['sha256sum','--quiet','-c',protected],cwd=workspace,check=True)
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d,0o755)
        binary = d+'/panel'
        subprocess.run(['g++','-std=c++20','-O3','-ffp-contract=off','driver.cpp',
                        *['core/'+base+'.cpp' for base in ('pop_model','generic_tree_prober',
                         'ancestral_tree_prober','coalescent','panel')],'-o',binary],
                       cwd=workspace,check=True,timeout=100,preexec_fn=limits)
        all_scores = np.array([check(binary,i) for i in range(len(REGIMES))])
    mean,peak = all_scores.mean(axis=0),all_scores.max(axis=0)
    print('pooled', *mean)
    print('worst', *peak)
    caps = np.array([CEILINGS[r[1]] for r in REGIMES])
    for k in CEILINGS:
        print('worst',k,*all_scores[[r[1]==k for r in REGIMES]].max(axis=0))
    print('failed axes', *np.flatnonzero(mean>POOL))
    print('cases exceeding at least two ceilings',int(((all_scores>caps).sum(axis=1)>=2).sum()))
    print('seconds',time.monotonic()-started)
    print('peak child KiB',resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    print('peak verifier KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    require((mean<=POOL).all() and (all_scores<=caps).all(), 'quality gate')

if __name__=='__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        print('Rejected:',str(error)[:300])
        raise SystemExit(1)
