from pathlib import Path
import hashlib
import shutil
import sys
import subprocess
import tempfile
import time
import os
import stat
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from phantom import chromosome, PANELS, COUNT
HASHES = {'panel.py': ['fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4', None], 'inheritance.py': ['00a8ddd0d89254a927a8adf41e5e0a76aa58c296821b1b2bcb5937d6fab08900', '66497bb510f47244af94b97cdd2726d2a397b86173bbb8269e6e16e018b9c365'], 'consistency.py': ['1f28bd4f2d1e9f9ed4805f5cedc8287d98e7b2983f5dd0e77e4ac566c3587431', '98374b32b306db5aea577b8dea0465ea351410645d6249fa64394c6654f43e58']}
LIMIT = np.array([.00225,.00311,.102,.190,.528,.00546])
WORST = np.array([.00640,.00625,.134,.272,.735,.00685])


def prepare(folder):
    for name,(prefix_hash,original) in HASHES.items():
        file = Path('/workspace')/name
        if file.is_symlink() or not file.is_file() or file.stat().st_size > 512*1024:
            raise ValueError(f"Expected regular source {name}")
        data = file.read_bytes()
        prefix = data.split(b'# EDIT BELOW\n',1)[0]
        if hashlib.sha256(prefix).hexdigest() != prefix_hash:
            raise ValueError(f"Protected code changed in {name}")
        if original and hashlib.sha256(data).hexdigest() == original:
            raise ValueError(f"Starter unmodified in {name}")
        (folder/name).write_bytes(data)
    shutil.copyfile(ROOT/'worker.py', folder/'worker.py')


def read_result(path, raw):
    t,n = raw.valid.shape
    size = t*n
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != size*17*8:
        raise ValueError("Unexpected result length")
    data = np.fromfile(path, dtype='<f8',count=size*17)
    if not np.isfinite(data).all() or data.min()<0 or data.max()>1:
        raise ValueError("Invalid probability")
    a,b,e = (v.reshape(t,n,-1) for v in np.split(data,[2*size,4*size]))
    if np.max(abs(e.sum(-1)-1))>1e-7 or b[0].any():
        raise ValueError("Invalid normalization or initial switch")
    if np.any(e[~raw.valid] != np.eye(13)[0]):
        raise ValueError("Invalid coverage mask")
    if np.any(b[1:]+1e-7<abs(a[1:]-a[:-1])) or np.any(b[1:]>1-abs(a[1:]+a[:-1]-1)+1e-7):
        raise ValueError("Inconsistent marginal probabilities")
    return a,b,e


def evaluate(observations):
    loss = np.zeros(6)
    count = np.zeros(6)
    for p,(h,x,label),(a,b,e) in observations:
        mask = p.valid
        y = label[mask]
        q = e[mask]
        call = q[:,1:].argmax(1)+1
        keep = q[:,1:].max(1)>=.5
        hit = keep & (call == y)
        loss[:5] += [((h-a)**2).sum(),((x[1:]-b[1:])**2).sum(),
                     ((np.eye(13)[y]-q)**2).sum(), (keep & ~hit).sum(),
                     ((y!=0) & ~hit).sum()]
        count[:5] += [h.size,x[1:].size,len(y),keep.sum(),(y!=0).sum()]
        for group in [p.unit<=2,(p.unit>2)&(p.unit<=6),p.unit>6]:
            use = mask & group[:,None]
            if use.any():
                loss[5] += abs((1-e[use,0]).sum()-np.count_nonzero(label[use]))
                count[5] += 2*use.sum()
    return loss,count


def run(regime, digest):
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        prepare(folder)
        observations = [chromosome(regime,k) for k in range(COUNT)]
        paths = []
        for i,(raw,_) in enumerate(observations):
            path = folder/f'chr{i}.npz'
            np.savez(path, **vars(raw))
            paths.append(path.name)
        for f in folder.iterdir():
            f.chmod(0o644)
        folder.chmod(0o755)
        out = folder/'out'
        out.mkdir()
        os.chown(out,65534,65534)
        subprocess.run([sys.executable,'-IB','worker.py',*paths], cwd=folder,
            env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','PATH':'/usr/bin:/bin'},
            user=65534,group=65534,extra_groups=[],check=True)
        predictions = []
        for (raw,truth),path in zip(observations,paths):
            arrays = read_result(out/(path+'.bin'),raw)
            predictions.append((raw,truth,arrays))
            for arr in arrays:
                digest.update(arr.tobytes())
        return evaluate(predictions)


def main():
    start = time.monotonic()
    # Harbor uploads the verifier after the submission has finished.
    # Keep simulation seeds out of the unprivileged prediction process.
    if ROOT == Path("/tests") and not ROOT.is_mount():
        ROOT.chmod(0o700)
    digest = hashlib.sha256()
    rows = []
    for r in range(len(PANELS)):
        l,c = run(r, digest)
        if np.any(c==0):
            raise ValueError("No calls or no denominator")
        rows.append((l,c))
        print("regime",r,*(f"{v:.10g}" for v in l/c),flush=True)
    l,c = np.sum(rows,axis=0)
    pooled = l/c
    print("pooled",*(f"{v:.10g}" for v in pooled))
    print("denominators",*c)
    print("predictions",digest.hexdigest())
    print("elapsed",time.monotonic()-start)
    print("failed pooled indices",np.flatnonzero(pooled>LIMIT).tolist())
    print("failed regime indices",[np.flatnonzero(l/c>WORST).tolist() for l,c in rows])
    if (pooled<=LIMIT).all() and all((l/c<=WORST).all() for l,c in rows):
        Path('/logs/verifier/reward.txt').write_text('1.0\n')


if __name__ == '__main__':
    try:
        main()
    except (ValueError,subprocess.CalledProcessError,FileNotFoundError) as exc:
        print("Rejected",exc)
