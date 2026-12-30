import sys, os, subprocess, json, io, struct, hashlib, threading, time, ast
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
import torch
from frozen import Backbone
from sessions import families, session

root = Path('/workspace')
logs = Path('/logs/verifier')
cases = []
peak = 0
limits = {
    'pooled':   [.0485, .063, .0104, .051, .000020, .117],
    'bridge':   [.048, .060, .0110, .063, .0000225, .155],
    'blink':    [.047, .058, .0125, .045, .000024, .094],
    'motion':   [.053, .071, .0113, .068, .000022, .174],
    'burst':    [.046, .058, .0112, .047, .0000185, .088],
    'blackout': [.0465, .060, .0082, .050, .0000195, .098],
    'combined': [.064, .085, .0130, .075, .000022, .202],
}
axes = 'field erased gain temporal weights margin'.split()


def check(group,name,ok,**detail):
    cases.append(dict(family=group,name=name,**{'pass':bool(ok)},**detail))


def report():
    summary = {}
    for c in cases:
        d = summary.setdefault(c['family'],dict(total=0,passed=0))
        d['total'] += 1
        d['passed'] += int(c['pass'])
    n = len(cases)
    p = sum(c['pass'] for c in cases)
    result = dict(counts={'total':n,'pass':p,'fail':n-p},families=summary,cases=cases,peak_bytes=peak)
    (logs/'results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    (logs/'reward.txt').write_text('1.0\n' if n and p==n else '0.0\n')


def monitor(proc):
    global peak
    while proc.poll() is None:
        try:
            rss = sum(int(Path('/proc',str(pid),'statm').read_text().split()[1])
                      for pid in (os.getpid(),proc.pid))*os.sysconf('SC_PAGE_SIZE')
            peak = max(peak,rss)
            if rss>3*1024**3:
                proc.kill()
        except OSError:
            return
        time.sleep(.05)


@torch.inference_mode()
def replay(z):
    v = torch.tensor(z,dtype=torch.float32)[None]
    t = model.temporal_transformer(model.embedding(v)+model.pos_embedding_temporal)
    s = model.spatial_transformer(model.channel_embedding(v)+model.pos_embedding_spatial)
    a = model.spatial_attn_pool(s).softmax(1)
    _,o = model.classifier(torch.cat((t.mean(1),(s*a).sum(1)),1))
    return [u.numpy().astype(float) for u in (t,a[:,:,0],o)]


def normalize(x,r,j):
    r = (r*j+np.cov(x))/ (j+1)
    d,u = np.linalg.eigh(r+np.eye(20))
    return r, ((u/np.sqrt(d))@u.T)@x


def exchange(proc,packet):
    buf = io.BytesIO()
    np.savez(buf,**packet)
    data = buf.getvalue()
    proc.stdin.write(struct.pack('<I',len(data))+data)
    proc.stdin.flush()
    for shape in [(20,1024)]*3+[(20,20),(1,8,40),(1,20),(1,2)]:
        v = np.frombuffer(proc.stdout.read(8*int(np.prod(shape))),'<f8').reshape(shape)
        if not np.isfinite(v).all():
            raise ValueError('nonfinite response')
        yield v


def mse(x):
    return np.mean(x*x)


def locks(group, batches):
    rms = np.sqrt(np.mean(batches,axis=1))
    for axis,results,limit in zip(axes,rms.T,limits[group]):
        value = float(results.max())
        check(group,group+'/'+axis,value<=limit,value=value,limit=limit,
              scores=results.tolist())


def run(i):
    group = families[i//2]
    vals = []
    r = clean = 0
    with subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],cwd=root,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        threading.Thread(target=monitor,args=(proc,),daemon=True).start()
        try:
            for j,(p,X,G) in enumerate(session(i)):
                label = f'{i}/{j}'
                x,g,z,ref,t,a,o = exchange(proc,p)
                u,b = p['modes'],p['basis']
                missing = ~p['valid']
                freq = np.fft.rfft(x)
                freq[:,16:161] = 0
                check(group,label+'/scalp',abs(x).max()<=100 and abs(x-u@(u.T@x)).max()<=1e-6
                      and abs(np.fft.irfft(freq)).max()<=1e-6)
                knots = g@np.linalg.pinv(b)
                check(group,label+'/contact',g.min()>=.45 and g.max()<=1.60 and
                      abs(g-knots@b).max()<=1e-6)
                if p['pilot'].any():
                    continuous = .82-1e-6 <= knots[:,0].min() and knots[:,0].max() <= 1.23+1e-6
                else:
                    continuous = abs(knots[:,0]-terminal).max()<=1e-6
                check(group,label+'/carry',continuous)
                terminal = knots[:,-1]
                r,expected = normalize(x,r,j)
                clean,Z = normalize(X,clean,j)
                check(group,label+'/online',abs(z-expected).max()<=1e-6 and np.allclose(ref,r,rtol=1e-10,atol=1e-8))
                pred = replay(z)
                check(group,label+'/graph',a.min()>=0 and abs(a.sum()-1)<=1e-6 and
                      all(abs(v-w).max()<=eps for v,w,eps in zip((t,a,o),pred,(2e-5,1e-7,2e-5))))
                t,a,o = pred
                T,H,O = replay(Z)
                m,M = o[0,1]-o[0,0], O[0,1]-O[0,0]
                check(group,label+'/decision',abs(M)<3 or m*M>0,clean_margin=M,margin=m)
                vals.append([mse(x-X)/mse(X),mse((x-X)[missing])/mse(X[missing]),
                             mse(g-G),mse(t-T),(.5*abs(a-H).sum())**2,(m-M)**2])
            proc.stdin.close()
            assert not proc.stdout.read(1) and proc.wait()==0
        finally:
            if proc.poll() is None:
                proc.kill()
    return vals


try:
    torch.set_num_threads(1)
    hashes = {'alignment.py':'96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e',
              'decoder.py':'b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2',
              'blocks.py':'a40c70b789d7b59042f3539a42a5a7a44285f69447bfc800c2b10084d440ce9a',
              'calibration.bin':'2309049ee7f2d11f2d51a6cbac9e897cc2632ef1d9dcef321840c1feb25304e5'}
    for name,h in hashes.items():
        same = hashlib.sha256((root/name).read_bytes()).hexdigest()==h
        check('integration',name,same == (name in ('blocks.py','calibration.bin')))
    ea = [n for n in ast.parse((root/'alignment.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='EA_online']
    def body(fn):
        return [ast.dump(node) for node in fn.body[bool(ast.get_docstring(fn) is not None):]]
    check("integration","EA_online",len(ea)==1 and body(ea[0])==body(ast.parse(Path("/tests/reference_ea.txt").read_text()).body[0]))
    if all(c['pass'] for c in cases):
        model = Backbone().load_calibration(root/'calibration.bin')
        values = []
        for i,group in enumerate(families):
            pair = [run(2*i),run(2*i+1)]
            locks(group,pair)
            values.extend(pair[0]+pair[1])
        locks('pooled',[values])
        check('integration','memory',0<peak<=3*1024**3)
except BaseException as err:
    check('integration','execution',False,error=type(err).__name__)
    import traceback
    traceback.print_exc()
report()
