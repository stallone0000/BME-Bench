import ast,concurrent.futures as cf,hashlib,io,json,os,struct,sys,traceback
from pathlib import Path
import multiprocessing as mp


def run_worker(reader, writer):
    # The clean fork server preloads only numerical libraries. Each child
    # imports the submitted modules after acquiring its own anonymous pipes.
    import runpy
    os.setsid()
    os.chdir('/workspace')
    os.dup2(reader.fileno(), 0)
    os.dup2(writer.fileno(), 1)
    reader.close()
    writer.close()
    sys.stdin = open(0, 'r', closefd=False)
    sys.path[:] = [p for p in sys.path if p and p != '/tests']
    runpy.run_path('/tests/worker.py', run_name='__main__')


if __name__ == '__main__':
    import numpy as np,torch
    from phantom import session,names,limits,B
    from blocks import Backbone
    torch.set_num_threads(1)
    torch.manual_seed(17)
    net=Backbone().load_calibration('/tests/calibration.bin')
    def check(cond,label):
        if not cond: raise ValueError(label)

    def source():
        for f in ('blocks.py','calibration.bin'):
            check(Path('/workspace',f).read_bytes()==Path('/tests',f).read_bytes(),f)
        for f,h in [('alignment.py','96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e'),('decoder.py','b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2')]:
            check(hashlib.sha256(Path('/workspace',f).read_bytes()).hexdigest()!=h,'unchanged '+f)
        def body(path):
            fn,=[k for k in ast.parse(Path(path).read_bytes()).body if isinstance(k,ast.FunctionDef) and k.name=='EA_online']
            return [ast.dump(s) for s in fn.body[int(ast.get_docstring(fn)!=None):]]
        check(body('/workspace/alignment.py')==body('/tests/starter.txt'),'EA body')

    def aligned(x,R):
        w,u=np.linalg.eigh(R+np.eye(20))
        return ((u/np.sqrt(w))@u.T)@x

    def near(a,b,tol,label):
        check(a.shape==b.shape and np.all(np.abs(a-b)<=tol),label)

    @torch.inference_mode()
    def infer(z,d=None):
        def run(name,arg):
            out=getattr(net,name)(arg)
            if name=='classifier': out=out[1]
            if d is not None:
                near(d[name],arg.numpy(),2e-5,name)
                near(d[name+'_out'],out.numpy(),2e-5,name+'_out')
            return out
        v=torch.tensor(z,dtype=torch.float32)[None]
        t=run('temporal_transformer',run('embedding',v)+net.pos_embedding_temporal)
        s=run('spatial_transformer',run('channel_embedding',v)+net.pos_embedding_spatial)
        a=run('spatial_attn_pool',s).softmax(1)
        o=run('classifier',torch.cat([t.mean(1),(a*s).sum(1)],1))
        if d is not None:
            for key,val in zip('tao',(t,a.squeeze(-1),o)):
                near(d[key],val.numpy(),1e-7 if key=='a' else 2e-5,key)
            check(d['a'].min()>=0 and abs(d['a'].sum(dtype=float)-1)<=1e-6,'simplex')
        return a.squeeze(-1).numpy(),float(o[0,1]-o[0,0])

    def evaluate(i):
        rows=[]
        proc=None
        try:
            reader, sender = ctx.Pipe(duplex=False)
            receiver, writer = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=run_worker, args=(reader, writer))
            proc.start()
            reader.close()
            writer.close()
            send = open(sender.fileno(), 'wb', closefd=False)
            recv = open(receiver.fileno(), 'rb', closefd=False)
            R=S=np.zeros((20,20))
            for j,(p,X,G) in enumerate(session(i)):
                buf=io.BytesIO()
                np.savez(buf,**p)
                send.write(struct.pack('<I',buf.tell())+buf.getvalue())
                send.flush()
                size,=struct.unpack('<I',recv.read(4))
                check(size<2000000,'response')
                d=dict(np.load(io.BytesIO(recv.read(size)),allow_pickle=False))
                x,g,z=d['x'],d['g'],d['z']
                check(np.max(abs(x))<=100,'voltage')
                m=p['modes']
                near(x,m@(m.T@x),1e-6,'modes')
                f=np.fft.rfft(x)
                f[:,16:161]=0
                check(np.max(abs(np.fft.irfft(f)))<=1e-6,'band')
                K=g@np.linalg.pinv(B)
                near(g,K@B,1e-6,'hat')
                check(.45<=g.min() and g.max()<=1.6,'gain range')
                if p['pilot'].any(): check(.819999<=K[:,0].min() and K[:,0].max()<=1.230001,'base')
                else: near(K[:,0],last,1e-6,'carry')
                last=K[:,-1]
                prior=d['prior']
                if j==0 and prior.ndim==0: prior=np.full_like(R,prior)
                near(prior,R,1e-8+1e-10*abs(R),'prior')
                R=(R*j+np.cov(x))/(j+1)
                S=(S*j+np.cov(X))/(j+1)
                near(d['ref'],R,1e-8+1e-10*abs(R),'updated')
                near(z,aligned(x,R),1e-6,'whitening')
                a,l=infer(z,d)
                H,L=infer(aligned(X,S))
                u=~p['valid']
                mse=lambda v: float(np.mean(v*v))
                rows.append(dict(window=j,margin=l,clean=L,decision=abs(L)<3 or l*L>0,
                    squared=[mse(x-X)/mse(X),mse((x-X)[u])/mse(X[u]),mse(g-G),(.5*float(abs(a-H).sum(dtype=float)))**2]))
            send.close()
            sender.close()
            check(recv.read(1)==b'', 'trailing output')
            proc.join()
            check(proc.exitcode == 0, 'exit')
            return rows,None
        except Exception as e:
            traceback.print_exc()
            return rows,str(e)[:250] or type(e).__name__
        finally:
            if proc is not None and proc.is_alive():
                proc.kill()
                proc.join()

    try:
        source()
        mp.set_forkserver_preload(['torch', 'numpy'])
        ctx = mp.get_context('forkserver')
        with cf.ThreadPoolExecutor(2) as pool: results=list(pool.map(evaluate,range(12)))
        source()
    except Exception as e:
        results=[([],str(e))]*12
    families={}
    cases=[]
    for i,(rows,error) in enumerate(results+[([r for rows,_ in results for r in rows],None)]):
        name=(names+['pooled'])[i]
        ok=error is None and len(rows)==(72 if i==12 else 6)
        if i<12:
            cases.append({'family':name,'check':'integration','pass':ok,'error':error})
            cases.append({'family':name,'check':'decision','pass':ok and all(r['decision'] for r in rows)})
        scores=np.sqrt(np.mean([r['squared'] for r in rows],0)).tolist() if ok else [None]*4
        for axis,v,b in zip(['field','erased','gain','weights'],scores,limits[i]):
            cases.append({'family':name,'check':axis,'value':v,'limit':float(b),'pass':bool(ok and v<=b)})
        families[name]=dict(scores=scores,windows=rows if i<12 else len(rows),passed=all(c['pass'] for c in cases if c['family']==name))
    Path(sys.argv[1]).write_text(json.dumps(dict(cases=cases,families=families),allow_nan=False))
