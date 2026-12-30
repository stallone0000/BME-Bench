from pathlib import Path
import sys,hashlib,time
import numpy as np
import torch
from cohort import sample
from reference import reference,metric
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
work=Path('/workspace')
sys.path.insert(0,str(work))
prefix=(work/'att_mil.py').read_bytes().split(b'    # PANEL EXTENSION')[0]
assert hashlib.sha256(prefix).hexdigest()=='0aaa6cd22a270a9baa58a987eeb60c99940c22a0cd7cd5b0d9fcda9ff9801d16'
assert hashlib.sha256((work/'MIL/model/torch_utils.py').read_bytes()).hexdigest()=='8058219042d88db1822249cd45b785b04e8cb4471995414e4d2937ae172bad43'
frozen={}
exec(prefix,frozen)

import io,subprocess
LIMIT=np.array([.0145,.01595,.0152,.0144])
CEILING=np.array([.0178,.019,.0178,.017])

@torch.inference_mode()
def run(seed,worker):
    results=[]
    digest=hashlib.sha256()
    for regime in range(12):
        rows=[]
        for rep in range(16):
            net,args,pairs=sample(seed+regime*100+rep,regime,frozen['MultiModal_Mixed_Attention_MIL'])
            message=io.BytesIO()
            torch.save((net.state_dict(),args,pairs),message)
            raw=message.getvalue()
            worker.stdin.write(len(raw).to_bytes(8,'little')+raw)
            worker.stdin.flush()
            expected=reference(net,*args)
            size=expected.numel()*8
            data=worker.stdout.read(size+8*len(pairs))
            assert len(data)==size+8*len(pairs),'incomplete model output'
            digest.update(data)
            got=torch.from_numpy(np.frombuffer(data[:size],np.float64).copy()).reshape_as(expected)
            torch.testing.assert_close(got,expected,atol=1e-8,rtol=1e-8)
            bits=torch.from_numpy(np.frombuffer(data[size:],np.int64).copy())
            rows.append(metric(expected,args[1],pairs,bits))
        results.append(np.mean(rows,0))
        print('regime',regime+1,*results[-1],flush=True)
    results=np.array(results)
    print('digest',digest.hexdigest())
    print('pool',*results.mean(0))
    guards=(2*results+results.sum(1,keepdims=True))/6
    print('worst',*guards.max(0))
    print('violations',*(guards>CEILING).sum(1))
    return np.all(results.mean(0)<=LIMIT) and np.all(guards<=CEILING)

if __name__=='__main__':
    start=time.monotonic()
    with subprocess.Popen([sys.executable,'-I','-B',str(Path(__file__).resolve().with_name('worker.py'))],
                          cwd=work,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
        try:
            passed=run(93715600,worker)
            worker.stdin.close()
            assert worker.wait(timeout=10)==0
        finally:
            if worker.poll() is None:
                worker.kill()
    print('runtime',time.monotonic()-start)
    sys.exit(0 if passed else 1)
