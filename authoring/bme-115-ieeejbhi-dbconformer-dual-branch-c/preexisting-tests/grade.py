import ast, hashlib, io, json, os, struct, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/tests')
from frozen import Backbone
from phantom import names,axes,limits,session,B

torch.set_num_threads(1)
torch.manual_seed(888)
root = Path('/workspace')
logs = Path('/logs/verifier')
cases = []
peak = 0
active = None
over = False
def watch():
    global peak,over
    while True:
        p = active
        try:
            pids = [os.getpid()]
            if p:
                pids.append(p.pid)
                children = Path(f'/proc/{p.pid}/task/{p.pid}/children')
                pids.extend(map(int,children.read_text().split()))
            rss = sum(int(Path(f'/proc/{pid}/statm').read_text().split()[1])
                      for pid in pids)*os.sysconf('SC_PAGE_SIZE')
            peak = max(peak,rss)
            if peak>3*1024**3:
                over = True
                if p: os.killpg(p.pid, 9)
        except OSError:
            pass
        time.sleep(.05)

def check(group,key,ok,**details):
    cases.append(dict(family=group,name=key,**{'pass':bool(ok)},**details))
    return bool(ok)

def report():
    families = {}
    for item in cases:
        fam = families.setdefault(item['family'],dict(total=0,fail=0))
        fam['total']+=1
        fam['fail']+=int(not item['pass'])
    for fam in families.values():
        fam['pass']=fam['total']-fam['fail']
    fail = sum(v['fail'] for v in families.values())
    (logs/'results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':len(cases)-fail,'fail':fail},
        families=families,cases=cases,peak_bytes=peak),indent=2,allow_nan=False))
    if not fail:
        (logs/'reward.txt').write_text('1.0\n')

def body(path):
    fn, = [x for x in ast.parse(path.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='EA_online']
    return [ast.dump(x) for x in fn.body[int(ast.get_docstring(fn)!=None):]]

def align(x,R,j):
    r = (R*j+np.cov(x))/(j+1)
    d,u = np.linalg.eigh(r+np.eye(20))
    return r,(u/np.sqrt(d))@u.T@x

@torch.inference_mode()
def replay(z):
    v = torch.tensor(z,dtype=torch.float32)[None]
    a,b = net.embedding(v),net.channel_embedding(v)
    p,q = a+net.pos_embedding_temporal,b+net.pos_embedding_spatial
    t,h = net.temporal_transformer(p),net.spatial_transformer(q)
    raw = net.spatial_attn_pool(h)
    w = raw.softmax(1)
    fused = torch.cat((t.mean(1),(w*h).sum(1)),1)
    o = net.classifier(fused)[1]
    return [r.numpy() for r in (t,w.squeeze(-1),o,v,a,v,b,p,t,q,h,h,raw,fused,o)]

def mse(v): return np.mean(np.square(v,dtype=float))
def close(a,b,tol=1e-6): return np.max(abs(a-b))<=tol
def margin(o): return float(o[0,1]-o[0,0])
def read(shape,dtype='<f8'):
    count = int(np.prod(shape))*np.dtype(dtype).itemsize
    data = active.stdout.read(count)
    if len(data)!=count: raise ValueError('incomplete worker output')
    a = np.frombuffer(data,dtype=dtype).reshape(shape)
    if not np.isfinite(a).all(): raise ValueError('nonfinite')
    return a
pinv = np.linalg.pinv(B)
def run(f,s):
    p = active
    p.stdin.write(b'S')
    prior = clean = np.zeros((20,20))
    scores = []
    for j,(packet,X,G) in enumerate(session(f,s)):
        key = f'{s}.{j}'
        group = names[f]
        buf = io.BytesIO()
        np.savez(buf,**packet)
        p.stdin.write(struct.pack('<I',buf.tell())+buf.getvalue())
        p.stdin.flush()
        x,g,z = [read(X.shape) for _ in range(3)]
        before,after = read(prior.shape),read(prior.shape)
        m = packet['modes']
        freq = np.fft.rfft(x)
        freq[:,16:161]=0
        check(group,key+'.field_support',abs(x).max()<=100 and close(x,m@(m.T@x)) and close(np.fft.irfft(freq),0))
        K = g@pinv
        start = ((K[:,0]>=.819999)&(K[:,0]<=1.230001)).all() if packet['pilot'].any() else close(K[:,0],last)
        check(group,key+'.controller',start and g.min()>=.45 and g.max()<=1.60 and close(g,K@B))
        last = K[:,-1]
        R,Z = align(x,prior,j)
        check(group,key+'.alignment',np.allclose(before,prior,1e-10,1e-8) and np.allclose(after,R,1e-10,1e-8) and close(z,Z))
        prior = R
        clean,Z0 = align(X,clean,j)
        truth = replay(Z0)
        pred = replay(z)
        sent = [read(v.shape,'<f4') for v in pred]
        check(group,key+'.graph',all(close(a,b,eps) for a,b,eps in zip(sent,pred,[2e-5,1e-7]+[2e-5]*13))
              and sent[1].min()>=0 and abs(sent[1].sum()-1)<=1e-6)
        M,r = margin(truth[2]),margin(pred[2])
        check(group,key+'.decision',abs(M)<3 or M*r>0,clean=M,submitted=r)
        u = ~packet['valid']
        scores.append([mse(x-X)/mse(X),mse((x-X)[u])/mse(X[u]),mse(g-G),
                       (.5*np.abs(pred[1]-truth[1]).sum(dtype=float))**2])
    if p.stdout.read(1)!=b'D':
        raise ValueError('worker exit')
    return scores

def main():
    global net,active
    threading.Thread(target=watch,daemon=True).start()
    for file,digest in zip(['blocks.py','calibration.bin','alignment.py','decoder.py'],[
        'a40c70b789d7b59042f3539a42a5a7a44285f69447bfc800c2b10084d440ce9a',
        '2309049ee7f2d11f2d51a6cbac9e897cc2632ef1d9dcef321840c1feb25304e5',
        '96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e',
        'b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2']):
        same = hashlib.sha256((root/file).read_bytes()).hexdigest()==digest
        check('integration',file,same==(file in ('blocks.py','calibration.bin')))
    check('integration','EA_online',body(root/'alignment.py')==body(Path('ea.txt')))
    if not all(v['pass'] for v in cases): return
    net = Backbone().load_calibration(root/'calibration.bin')
    active = p = subprocess.Popen([sys.executable,'-IB','/tests/launcher.py'],cwd=root,
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,start_new_session=True)
    try:
        data = np.array([run(f,0) for f in range(1,len(names))])
        p.stdin.close()
        if p.stdout.read(1) or p.wait()!=0:
            raise ValueError('launcher exit')
    finally:
        if p.poll() is None:
            try:
                os.killpg(p.pid,9)
            except ProcessLookupError:
                pass
        p.wait()
        active = None
    scores = np.sqrt(np.vstack([data.mean((0,1)),data.mean(1)]))
    for group,row,bounds in zip(names,scores,limits):
        for axis,value,limit in zip(axes,row,bounds):
            check(group,axis,value<=limit,value=value,limit=limit)
    check('integration','memory',not over)
try:
    main()
except Exception as exc:
    check('integration','execution',False,error=str(exc)[:250])
report()
