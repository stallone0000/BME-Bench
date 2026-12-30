import hashlib
import sys
import types
import subprocess
import tempfile
import time
import resource
from pathlib import Path
import numpy as np
import torch

ROOT = Path('/workspace')
TESTS = Path(__file__).resolve().parent
sys.path.insert(0,str(TESTS))
torch.set_num_threads(1)
START = time.monotonic()
SEEDS = tuple(map(int,sys.argv[1:])) if len(sys.argv)>1 else (953134,3682977208)
assert len(SEEDS)==2
REPS = 40
POOL = np.array([.152, .190, .127, .074, .177])
LIMIT = np.array([.178, .229, .146, .087, .206])


def check(b,expected):
    if hashlib.sha256(b).hexdigest()!=expected:
        raise ValueError('changed fixed interface')


def load_clean():
    check((ROOT/'run.py').read_bytes(),'05dbc180673cc3cd86c8f32a44c638b33fc003579d19499659da0aaa51fab1fc')
    win = (ROOT/'windows.py').read_bytes()
    check(win,'474d86b533f3ae5d53586d8fa35d308e5a8c93073f64e1d18835249d9496428a')
    code = (ROOT/'volume.py').read_bytes()
    if hashlib.sha256(code).hexdigest()=='09393ccc573bd23e077ec3252c47f835bac08ace4c6ebd6ff1c7394246f2ca85':
        raise ValueError('unchanged volume module')
    prefix = code.split(b'    def forward_decoder(',1)[0]
    check(prefix,'12eb32ccbf9cb374bc2ad7512510d71d2d403571f0fb942ee86bd94d3a166a54')
    for name,source in [('windows',win),('volume',prefix)]:
        mod = sys.modules[name] = types.ModuleType(name)
        exec(compile(source,name+'.py','exec'),mod.__dict__)


def validate(path,p):
    shape = (2,*p['shape'])
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=128+8*np.prod(shape):
        raise ValueError('invalid output file')
    x = np.load(path,allow_pickle=False)
    if x.shape!=shape or x.dtype!=np.float64 or not np.isfinite(x).all():
        raise ValueError('invalid fields')
    for img,maps in zip(x,np.split(p['maps'],[int(p['split'])])):
        basis = maps.reshape(len(maps),-1).T
        v = img.reshape(-1,shape[-1])
        residual = v-basis@np.linalg.lstsq(basis,v,rcond=None)[0]
        if not np.max(np.abs(residual))<=1.e-7:
            raise ValueError('unsupported spatial component')
    return x


def grade():
    load_clean()
    from phantom import make,profiles
    from measure import measure
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src,dst = root/'data',root/'result'
        src.mkdir()
        dst.mkdir()
        cases = []
        for regime in range(len(profiles)):
            for trial in range(REPS):
                p,truth,labels,mask,raw = make(SEEDS[trial//20],regime,trial%20)
                key = f'{len(cases):04}'
                np.savez(src/(key+'.npz'),**p)
                del p['tokens']
                cases.append((p,truth,labels,mask,raw))
        print('prepared',len(cases),'clips',round(time.monotonic()-START,2),flush=True)
        subprocess.run([sys.executable,'-B','run.py',src,dst],check=True,cwd=ROOT)
        for i,args in enumerate(cases):
            pred = validate(dst/f'{i:04}.npy',args[0])
            rows.append(measure(pred,*args))
    if not np.isfinite(rows).all():
        raise ValueError('invalid score')
    res = np.array(rows).reshape(-1,REPS,5).mean(1)
    pooled,worst = res.mean(0),res.max(0)
    for j,v in enumerate(res):
        print(f'R{j:02}',*v,'miss',int(np.sum(v>LIMIT)))
    print('pooled',*pooled,'miss',int(np.sum(pooled>POOL)))
    print('worst',*worst)
    return bool(np.all(pooled<=POOL) and np.all(worst<=LIMIT))


if __name__=='__main__':
    ok=grade()
    print('seconds',round(time.monotonic()-START,2),'rss KiB parent/child',
          resource.getrusage(0).ru_maxrss,resource.getrusage(-1).ru_maxrss)
    sys.exit(0 if ok else 1)
