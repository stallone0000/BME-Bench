import numpy as np
import hashlib, pathlib, subprocess, tempfile, sys, time
from phantom import CASES, N, study

LIMIT = np.array([.076,1.36,.0153,.061,.297])
WORST = np.array([[.094,1.55,.023,.077,.355]]*11+[[.101,1.74,.024,.080,.355]])


def metrics(pred, truth):
    assert np.isfinite(pred).all()
    assert pred.min() >= 4 and pred.max() <= 43
    assert (pred[:,:,1]-pred[:,:,0] >= 2).all()
    assert np.abs(pred-np.roll(pred,1,-1)).max() <= 4
    # Sector areas, in units of pi/48
    a,b = np.moveaxis(pred[:,1:]**2,2,0)
    x,y = np.moveaxis(truth[:,1:]**2,2,0)
    area = lambda z: z.sum(axis=-1)
    overlap = area(np.maximum(0,np.minimum(b,y)-np.maximum(a,x)))
    dice = 1-2*overlap/(area(b-a)+area(y-x))
    tail = np.sort(np.abs(pred[:,1:]-truth[:,1:]).reshape(-1,96),axis=1)[:,-10:]
    motion = np.diff(pred-truth,axis=1)
    return np.array([dice.mean(),tail.mean(),np.abs(area(a)/area(x)-1).mean(),
                     np.abs(area(b-a)/area(y-x)-1).mean(), np.mean(np.abs(motion))])



def fixed_digest(name, code):
    if name != 'stream.py':
        assert code.count('# BEGIN EDIT\n') == code.count('# END EDIT\n') == 1
        head, body = code.split('# BEGIN EDIT\n')
        _, tail = body.split('# END EDIT\n')
        code = head + chr(0) + tail
    return hashlib.sha256(code.encode()).hexdigest()

EXPECTED = {'stream.py': '8a5b7e5dac62a41f0d5cb8181c7ccca1b11096dd77c8cf0f3be96229936e0c99', 'bank.py': 'e149ece4c53e5e6989955ca3178a30af5c7db0a87a9efc1afd06dbc757e858d0', 'adapter.py': 'b39b670347b83e7ed84c871e6bc3ef1fbe6f002f10e49b8e6d17fb469ad30c45'}


def main(seed):
    np.set_printoptions(precision=12, linewidth=260)
    start = time.monotonic()
    result = []
    with tempfile.TemporaryDirectory() as d:
        for name in ('stream.py','bank.py','adapter.py'):
            src = pathlib.Path('/workspace',name).read_text()
            if fixed_digest(name,src) != EXPECTED[name]:
                raise ValueError('changed fixed engine')
            pathlib.Path(d,name).write_text(src)
        worker = subprocess.Popen([sys.executable,'-B','stream.py',str(len(CASES)*N)],cwd=d,
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        try:
            for i in range(len(CASES)):
                ys, ps = [], []
                for j in range(N):
                    frames, truth = study(seed,i,j)
                    ys.append(truth)
                    out = []
                    for packet in frames:
                        worker.stdin.write(packet.tobytes())
                        worker.stdin.flush()
                        raw = worker.stdout.read(384)
                        if len(raw)!=384:
                            raise ValueError('incomplete contour')
                        out.append(np.frombuffer(raw,'<f4').reshape(2,48))
                    ps.append(out)
                score = metrics(np.asarray(ps,dtype=float),np.asarray(ys))
                result.append(score)
                print(i,score,flush=True)
            worker.stdin.close()
            assert not worker.stdout.read(1) and worker.wait()==0
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    values = np.array(result)
    print('pool',values.mean(0),'max',values.max(0),'seconds',time.monotonic()-start)
    print("regime failures", (values>WORST).sum(1))
    return (values.mean(0)<=LIMIT).all() and (values<=WORST).all()


if __name__ == '__main__':
    sys.exit(0 if main(int(sys.argv[1]) if len(sys.argv)>1 else 372401) else 1)
