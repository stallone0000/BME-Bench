import ast
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path("/workspace")
HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE), str(ROOT)])
import numpy as np

SEED = 862591473
REPS = 4
POOLED = np.array([.00240,.00440,.02520,.01295,.02080,.01385])
LIMITS = np.tile([.00360,.00581,.0334,.01660,.02670,.01990],(12,1))


def integrity():
    for line in (HERE/"immutable").read_text().splitlines():
        checksum, name = line.split()
        data = (ROOT/name).read_bytes()
        if name in ("DataPath.py", "run_parameter_images.py"):
            tree = ast.parse(data)
            cls, method = ("DataPath","estimate_gain") if name=="DataPath.py" else ("ParameterImages","recover")
            target, = [n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls]
            node, = [n for n in target.body if isinstance(n,ast.FunctionDef) and n.name==method]
            node.body = []
            data = ast.dump(tree).encode()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"protected code changed in {name}")


def load(path, shape):
    size = int(np.prod(shape))
    if not path.is_file() or path.is_symlink() or path.stat().st_size != 8*size:
        raise ValueError("invalid array file")
    value = np.fromfile(path,dtype="<f8",count=size).reshape(shape)
    if not np.isfinite(value).all():
        raise ValueError("nonfinite result")
    return value


def rms(x):
    return np.sqrt(np.mean(x*x))


def measure(model, d, truth):
    import torch
    from imaging import DatasetSuperpixelImage
    gain, p, basis, mask = truth
    g = load(d/"gain",gain.shape)
    c = load(d/"coeff",p.shape)
    if ((g<.4)|(g>2.5)).any() or ((c<0)|(c>1)).any():
        raise ValueError("gain or coefficient range")
    def maps(a):
        total = a[...,2]+a[...,3]
        if ((total<.1)|(total>1)).any():
            raise ValueError("haemoglobin range")
        return np.stack([a[...,2]/total,total,a[...,4]],axis=-1)
    err = maps(c)-maps(p)
    edges = []
    for axis in (0,1):
        both = np.diff(mask.astype(int),axis=axis)==0
        both &= np.take(mask, np.arange(mask.shape[axis]-1),axis=axis)
        edges.append(np.diff(err,axis=axis)[both])
    cubes = [np.exp(-v@basis.T) for v in (p,c)]
    normalized = [v[mask]/v[mask].sum(-1,keepdims=True) for v in cubes]
    with torch.inference_mode():
        batch = torch.cat([DatasetSuperpixelImage(torch.tensor(v,dtype=torch.float32),
                           torch.from_numpy(mask))[0] for v in cubes])
        features, logits = model({"features":batch})
        relative = [float((f[1]-f[0]).norm()/f[0].norm().clamp_min(1e-8)) for f in features]
        sites = [f.shape[-2]*f.shape[-1] for f in features]
        response = np.average(relative, weights=sites) + .02*rms((logits[1]-logits[0]).numpy())
    return np.array([rms(np.log(g/gain)),100*rms(normalized[0]-normalized[1]),
                     rms(err[mask,0]),rms(err[mask,1:]),rms(np.concatenate(edges)),response])


def verify(seed=SEED):
    start = time.monotonic()
    integrity()
    from phantom import sample
    with TemporaryDirectory() as wd:
        wd = Path(wd)
        samples = []
        for j in range(12):
            for k in range(REPS):
                d = wd/f"sample-{j*REPS+k:03d}"
                d.mkdir()
                samples.append((d,sample(d,seed,j,k)))
        subprocess.run([sys.executable,"-IB",str(ROOT/"process.py"),str(wd)],check=True)
        print("scan processing seconds",round(time.monotonic()-start,3),flush=True)
        integrity()
        import torch
        torch.manual_seed(0)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        from imaging import ImageModel
        model = ImageModel().eval()
        scores = np.array([measure(model,d,truth) for d,truth in samples])
    per = scores.reshape(12,REPS,6).mean(1)
    pooled = per.mean(0)
    print("gain spectrum oxygen loads detail response")
    for j,row in enumerate([*per,pooled]):
        limits = LIMITS[j] if j<12 else POOLED
        print(f"{j:2}", *(f"{v:.9f}" for v in row), "miss", np.flatnonzero(row>limits).tolist())
    peak = Path("/sys/fs/cgroup/memory.peak")
    print("elapsed",round(time.monotonic()-start,3),"peak",peak.read_text().strip() if peak.exists() else "unavailable")
    return bool((per<=LIMITS).all() and (pooled<=POOLED).all())


if __name__ == "__main__":
    sys.exit(0 if verify() else 1)
