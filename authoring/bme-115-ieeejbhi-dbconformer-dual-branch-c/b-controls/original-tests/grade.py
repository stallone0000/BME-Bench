import hashlib
from pathlib import Path
import subprocess
import sys
import time

start = time.monotonic()
import numpy as np
import torch

root = Path('/workspace')
here = Path(__file__).resolve().parent
sys.path.append(str(here))
from phantom import session, families

names = np.array(['scalp', 'erased', 'gain', 'temporal', 'attention', 'margin'])
pooled = np.array([.092, .150, .0196, .083, .000032, .162])
worst = np.array([.120, .195, .037, .131, .000039, .308])
frozen = {
    'calibration.bin': '2309049ee7f2d11f2d51a6cbac9e897cc2632ef1d9dcef321840c1feb25304e5',
    'blocks.py': 'a40c70b789d7b59042f3539a42a5a7a44285f69447bfc800c2b10084d440ce9a',
}
starter = {
    'alignment.py': '96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e',
    'decoder.py': 'b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2',
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def exchange(worker, packet, first):
    worker.stdin.write(b'S' if first else b'T')
    for key in ('y','valid','modes','pilot','aux','basis','sigma'):
        worker.stdin.write(packet[key].tobytes())
    worker.stdin.flush()
    n = 3*20480+342
    data = np.frombuffer(worker.stdout.read(n*8), dtype='<f8')
    check(len(data)==n and np.isfinite(data).all(), 'incomplete or nonfinite')
    fields = data[:-342].reshape(3,20,1024)
    return *fields, data[-342:-22].reshape(8,40), data[-22:-2], data[-2:]


def align(x, total, count):
    centered = x-x.mean(axis=1,keepdims=True)
    total += centered@centered.T/1023
    d,u = np.linalg.eigh(np.eye(20)+total/count)
    return (u/np.sqrt(d))@u.T@x


@torch.inference_mode()
def telemetry(net, z):
    inp = torch.tensor(z[None],dtype=torch.float32)
    t = net.temporal_transformer(net.embedding(inp)+net.pos_embedding_temporal)
    s = net.spatial_transformer(net.channel_embedding(inp)+net.pos_embedding_spatial)
    a = torch.softmax(net.spatial_attn_pool(s).squeeze(-1),dim=-1)
    fused = torch.cat([t.mean(1), a[:,None,:].bmm(s).squeeze(1)],dim=1)
    logits = net.classifier(fused)[1]
    return tuple(v[0].double().numpy() for v in (t,a,logits))


def power(x):
    return np.mean(x*x)


def score(worker, net, index):
    total = np.zeros((20,20))
    true_total = total.copy()
    errors = []
    reversals = 0
    for i,(p, ref, gain, _) in enumerate(session(index),1):
        x, g, z, t, a, out = exchange(worker, p, i==1)
        check(np.max(abs(x))<=100 and g.min()>=.45 and g.max()<=1.6, 'range')
        L,B = p['modes'],p['basis']
        check(np.max(abs(x-L@(L.T@x)))<=1e-6, 'off montage')
        spec = np.fft.rfft(x)
        spec[:,16:161] = 0
        check(np.max(abs(np.fft.irfft(spec)))<=1e-6, 'out of band')
        check(np.max(abs(g-(g@np.linalg.pinv(B))@B))<=1e-6, 'gain bandwidth')
        target = align(x,total,i)
        check(np.max(abs(z-target))<=1e-6, 'alignment')
        expected_values = telemetry(net,z)
        for measured, expected, tol in zip((t,a,out), expected_values, (2e-5, 1e-7, 2e-5)):
            check(np.max(abs(measured-expected))<=tol, 'inconsistent decoder')
        check(a.min()>=0 and abs(a.sum()-1)<=1e-6, 'attention normalization')
        # Score an independent replay of the calibrated graph.
        t,a,out = expected_values
        rt,ra,ro = telemetry(net,align(ref,true_total,i))
        missing = ~p['valid']
        margin, clean = out[1]-out[0], ro[1]-ro[0]
        reversals += int(abs(clean)>=3 and margin*clean<=0)
        errors.append([power(x-ref)/power(ref),
                       power((x-ref)[missing])/power(ref[missing]),
                       power(g-gain), power(t-rt),
                       (.5*abs(a-ra).sum())**2, (margin-clean)**2])
    return np.array(errors), reversals


def report(label, values, limits, flips):
    bad = names[values>limits]
    print(label, ' '.join('%.10g'%v for v in values), 'flips',flips,
          'violations',','.join(bad) or '-')
    return len(bad)==0 and flips==0


def main():
    for name, digest in {**frozen, **starter}.items():
        same = hashlib.sha256((root/name).read_bytes()).hexdigest()==digest
        check(same==(name in frozen), 'integration '+name)
    sys.path.append(str(root))
    from blocks import Backbone
    torch.manual_seed(17)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net = Backbone().load_calibration(root/'calibration.bin')
    good = True
    rows = []
    total_flips = 0
    worker = subprocess.Popen([sys.executable,'-IB',str(here/'worker.py')],
                              cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        for j in range(len(families)):
            row, flips = score(worker, net, j)
            rows.append(row)
            total_flips += flips
            good &= report('R%02d'%(j+1), np.sqrt(row.mean(0)), worst, flips)
        worker.stdin.close()
        check(worker.wait(timeout=15)==0, 'worker exit')
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    good &= report('ALL',np.sqrt(np.concatenate(rows).mean(0)),pooled,total_flips)
    print('elapsed_sec',round(time.monotonic()-start,3))
    return int(not good)


if __name__ == '__main__':
    sys.exit(main())
