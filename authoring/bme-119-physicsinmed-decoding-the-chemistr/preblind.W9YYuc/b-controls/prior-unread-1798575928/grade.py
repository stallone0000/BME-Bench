"""Check the fixed engine and run each reconstruction independently."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile
import numpy as np

ROOT = Path('/workspace')
HERE = Path(__file__).resolve().parent
LOCK = {
    'bench.py': '0beaba7ae6d9024f24725b63f537ca430c3912c61035319309845723a849eb69',
    'water.py': 'bdb1360c7aa7f58da0ca268317d61df1697e96603bf5a854491b66ce10f303ca',
    'rates.py': '10d7f436dbeb02297918d57e49fced5734278c12c9dbc984b54f5dd1f930410d',
    'water.toml': '3597911e4b3e6617197e14d519be211314d9835be54387a652b4abca2e76e6ec',
    'yields.csv': '71bb32b8fc7df4d76ec4179e5ea73c8548c563c4fa09a92a77cc39c537353574',
}
def require(check, message):
    if not check:
        raise ValueError(message)

def locked():
    for file,digest in LOCK.items():
        path = ROOT/file
        require(path.is_file() and not path.is_symlink() and
                hashlib.sha256(path.read_bytes()).hexdigest()==digest,
                'changed physical library or driver: '+file)

locked()
sys.path.insert(0,str(HERE))
# Only load the fixed physical definitions in the reference process.
with tempfile.TemporaryDirectory() as trusted:
    for name in LOCK:
        if name!='bench.py':
            (Path(trusted)/name).write_bytes((ROOT/name).read_bytes())
    sys.path.insert(0,trusted)
    from phantoms import GRID, make
    from physics import integrate
    sys.path.pop(0)

AXES = ['pulse','peroxide','oxygen','acidity','turnover','rate']
POOL = np.array([.029,.00273,.00150,.00144,.0352,.0168])
CEILING = np.array([.0404,.00495,.00214,.00284,.0584,.0216])

def rms(x):
    return np.sqrt(np.mean(np.square(x)))

def score(a,y):
    s,t = a['state'],y['state']
    return np.array([rms((a['dose']-y['dose'])/y['dose']),
                     rms(s[:,1]-t[:,1]), rms(s[:,0]-t[:,0]),
                     rms(np.log10(s[:,2]/t[:,2])),
                     rms((a['flux']-y['flux'])/np.maximum(y['flux'].mean(0),.002)),
                     rms(np.arcsinh(a['speed'])-np.arcsinh(y['speed']))])

def run(p,truth):
    with tempfile.TemporaryDirectory() as work:
        inp = Path(work)/'record.npz'
        out = Path(work)/'result.npz'
        np.savez(inp,**p)
        subprocess.run([sys.executable,'-B','bench.py',str(inp),str(out)],
                       cwd=ROOT,check=True)
        locked()
        require(out.is_file() and out.stat().st_size<1000000,'missing or oversized result')
        with zipfile.ZipFile(out) as z:
            require(sum(f.file_size for f in z.infolist())<1000000,'oversized result')
        with np.load(out,allow_pickle=False) as result:
            require(set(result.files)==set(truth),'result keys')
            a = {key: result[key] for key in truth}
    for key,value in a.items():
        require(value.shape==truth[key].shape and value.dtype==np.float64 and
                np.isfinite(value).all() and value.min()>=-1e-9,'invalid '+key)
    require((a['state'][:,2]>0).all(),'hydronium')
    ratio = a['dose']/p['nominal']
    require(ratio.min()>=.2 and ratio.max()<=3 and
            abs(a['dose'].sum()-p['nominal'].sum())<=1e-6,'dose bounds or total')
    replay = integrate(p,a['dose'],p['target'])
    diffs = [abs(a[k]-replay[k]).max() for k in ['state','flux']]
    diffs.append(abs(np.arcsinh(a['speed'])-np.arcsinh(replay['speed'])).max())
    require(max(diffs[:2])<=2e-6 and diffs[2]<=2e-4,'inconsistent physical replay')
    return score(a,truth),diffs

def failures(values,limits):
    return [key for key,v,m in zip(AXES,values,limits) if not v<=m]

def main():
    scores,checks = [],[]
    for i in range(len(GRID)):
        s,c = run(*make(i))
        scores.append(s)
        checks.append(c)
        print(json.dumps(dict(record=i,errors=s.tolist(),failed=failures(s,CEILING))),flush=True)
    pool = np.sqrt(np.mean(np.square(scores),axis=0))
    worst = np.max(scores,axis=0)
    print(json.dumps(dict(pooled=pool.tolist(),worst=worst.tolist(),
                          consistency=np.max(checks,axis=0).tolist(),
                          failed=failures(pool,POOL),failed_worst=failures(worst,CEILING))))
    return not (failures(pool,POOL) or failures(worst,CEILING))

if __name__=='__main__':
    sys.exit(0 if main() else 1)
