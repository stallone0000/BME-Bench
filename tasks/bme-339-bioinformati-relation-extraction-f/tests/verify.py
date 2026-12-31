import sys, pickle, subprocess, time, hashlib, types
from pathlib import Path
import numpy as np
import pandas as pd
source = Path('/workspace/evidence.py').read_bytes()
assert hashlib.sha256(source).hexdigest()=='e883c18367a9361344cf48b6c73d95e06ac2ad65f5d28c83a9737dc66cf79d18'
evidence = sys.modules['evidence'] = types.ModuleType('evidence')
exec(compile(source, 'evidence.py', 'exec'), evidence.__dict__)
from cases import make, PANELS
from graph import aggregate_relations

POOL = np.array([.0545,.0111,.0319,.0377,.01395,.0605])
WORST = np.array([.0615,.0203,.0404,.0425,.0253,.082])
def graph(frame, values):
    x = frame[['e1_str_norm','e2_str_norm','PMCID']].copy()
    x['processed_relation'] = np.array(evidence.labels)[values]
    doc, combo = aggregate_relations(x)
    lookup = dict(zip(evidence.labels,range(10)))
    d = np.full(frame.block.nunique(),9)
    keys = ['e1_str_norm','e2_str_norm','PMCID']
    indices = frame[keys+['block']].drop_duplicates().set_index(keys).block
    d[indices.loc[pd.MultiIndex.from_frame(doc[keys])]] = doc.doc_relation.map(lookup)
    scores = combo.set_index(['e1_str_norm','e2_str_norm'])[['as_score','ee_score']]
    return d, scores

def evaluate(frame, y, p):
    audit = frame.audit.to_numpy()
    assert np.all((audit==-1)|(audit==p)), 'changed adjudication'
    assert not np.any(np.isin(p,[5,7]) & ((frame.e1_type!='foodRelated')|(frame.e2_type!='foodRelated'))), 'impossible composition'
    g, a = graph(frame,y)
    r, h = graph(frame,p)
    a, h = a.align(h,join='outer',fill_value=0)
    delta = (a-h).abs().sum().values
    direct = np.array([0,1,-1,1,-1,1,0,-1,0,0])
    return np.array([((y!=p)&(audit<0)).sum(),((g<8)&(r>=8)).sum(),
                     ((g>=8)&(r<8)).sum(),(direct[g]!=direct[r]).sum(),*delta]),np.array([
                     (audit<0).sum(),(g<8).sum(),(g>=8).sum(),len(g),
                     frame.edge.nunique(),frame.edge.nunique()])

def run(seed):
    start=time.monotonic()
    num = np.zeros(6)
    den = np.zeros(6)
    good = True
    fingerprint = hashlib.sha256()
    with subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,cwd='/workspace') as w:
        try:
            for k, (name,*_) in enumerate(PANELS):
                u,v = np.zeros(6),np.zeros(6)
                context = rows = 0
                for replica in range(4):
                    raw, y = make(seed+replica,k)
                    context += int((raw.section==2).sum())
                    rows += len(raw)
                    f = evidence.normalize(raw)
                    pickle.dump(f,w.stdin,protocol=5)
                    w.stdin.flush()
                    p = np.frombuffer(w.stdout.read(len(y)),dtype='u1')
                    assert len(y)==len(p) and p.max()<10
                    fingerprint.update(p.tobytes())
                    part,base = evaluate(f,y,p)
                    u+=part
                    v+=base
                num+=u
                den+=v
                print(name,*(f'{z:.8f}' for z in u/v), flush=True)
                caps = WORST.copy()
                if 3*context >= rows:
                    caps[3] = .0525
                    print("context-dense",name,flush=True)
                good &= bool((u/v<=caps).all())
            w.stdin.close()
            assert w.wait(timeout=10)==0
        finally:
            if w.poll() is None:
                w.kill()
    print('pooled',*(f'{z:.8f}' for z in num/den))
    print('digest',fingerprint.hexdigest())
    print('elapsed',round(time.monotonic()-start,3),'memory.peak',Path('/sys/fs/cgroup/memory.peak').read_text().strip() if Path('/sys/fs/cgroup/memory.peak').exists() else 'n/a')
    return good and (num/den<=POOL).all()

if __name__=='__main__':
    sys.exit(0 if run(int(sys.argv[1]) if len(sys.argv)>1 else 34092857) else 1)
