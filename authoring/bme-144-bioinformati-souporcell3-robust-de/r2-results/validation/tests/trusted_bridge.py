"""Public adapter for the compiled projection and both submission hooks."""
import sys
import subprocess
import numpy as np


def check(value, shape, lo=0., hi=1.):
    a = np.asarray(value)
    if (a.shape != shape or a.dtype.kind not in "biuf" or not np.isfinite(a).all()
            or a.min() < lo or a.max() > hi):
        raise ValueError(f"expected finite {shape} in [{lo}, {hi}]")
    return np.asarray(a, np.float64)


def project(data, result, executable='/usr/local/bin/project'):
    n,l = data["alt"].shape
    k = int(data["k"])
    start, w, lock = result
    start = check(start,(k,l),.001,.999)
    w = check(w,(n,))
    lock = check(lock,(k,))
    if not np.array_equal(lock,lock.astype(bool)) or lock.sum() > k//2:
        raise ValueError("invalid lock mask")
    raw = (data["alt"].tobytes()+data["ref"].tobytes()+lock.astype('u1').tobytes()
           + w.astype('<f4').tobytes()+start.astype('<f4').tobytes())
    buf = subprocess.check_output([executable,str(n),str(k),str(l)],input=raw)
    labels = np.frombuffer(buf,'u1',n)
    a,d = np.frombuffer(buf,'<f4',offset=n).reshape(2,k,l).astype(float)
    return labels, dict(count=a-1,total=d-2)


def validate(data, result):
    k = int(data["k"])
    g,p = result
    g = check(g,data["total"].shape)
    p = check(p,(len(data["alt"]),k*(k+1)//2))
    if np.max(abs(p.sum(1)-1)) > 1e-6:
        raise ValueError("assignment rows must sum to one")
    return g,p


if __name__ == "__main__":
    module, path, dest = sys.argv[1:]
    with np.load(path,allow_pickle=False) as z:
        data = {key:z[key].item() if z[key].ndim==0 else z[key] for key in z}
    n,l = data['alt'].shape
    k = data['k']
    if module == 'cluster':
        from cluster import initialize
        result = initialize(**data)
        shapes = [(k,l),(n,),(k,)]
    else:
        from consensus import resolve
        result = resolve(**data)
        shapes = [(k,l),(n,k*(k+1)//2)]
    with open(dest,'wb') as out:
        for a,shape in zip(result,shapes,strict=True):
            if np.shape(a) != shape:
                raise ValueError(f'expected {shape}')
            if np.asarray(a).dtype.kind not in 'biuf':
                raise ValueError("numeric arrays only")
            out.write(np.asarray(a,'<f8').tobytes())


def transfer(data, probability):
    """Pool effective singlet counts on the outgoing half of the panel."""
    k = data["k"]
    w = data["alt"].shape[1] // 2
    mass = np.ascontiguousarray(probability[:, :k].T, dtype=np.float64)
    alt = data["alt"][:, w:]
    d = alt + data["ref"][:, w:]
    discount = 1 / (1 + data["burst"] * np.maximum(d.astype(float) - 1, 0))
    zeros = np.zeros((k, w))
    return dict(count=np.hstack((mass @ (alt * discount), zeros)),
                total=np.hstack((mass @ (d * discount), zeros)))


def retain(data, dosage, probability):
    """Select the next overlap from the outgoing panel by dosage dispersion."""
    stats = transfer(data, probability)
    w = data['alt'].shape[1] // 2
    rank = np.argsort(-np.var(dosage[:, w:], axis=0), kind='stable')
    for value in stats.values():
        value[:, rank[2*w//3:]] = 0
    return stats, rank[:2*w//3]
