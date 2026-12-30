"""Streaming verification in a trusted process."""
import sys, os, time, json, subprocess, traceback, hashlib, resource
import numpy as np
sys.path[:0] = ['/opt/reader','/tests']
from relation import RelationExtractor
from reader import extract
from utils import tokenize
from stream import REGIMES, stream
from workloads import generate_audit_unit_cases, generate_boundary_decode_cases, validate_contract_packet
from measure import Law, tables, evaluate, reference_audit_counts

def _write_outputs(cases_log, families, elapsed, extra=None):
    os.makedirs("/logs/verifier", exist_ok=True)
    total = len(cases_log)
    passed = sum(1 for c in cases_log if c["pass"])
    failed = total - passed
    reward = 1.0 if (total > 0 and failed == 0) else 0.0

    results = {
        "counts": {"total": total, "pass": passed, "fail": failed},
        "elapsed_sec": round(elapsed, 3),
        "reward": reward,
        "families": families,
        "summary": extra or {},
        "cases": cases_log,
    }
    with open("/logs/verifier/results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open("/logs/verifier/reward.txt", "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")



SEED = 1952319221
REPS = 68
AXES = ('annotation','fact','flow','diversion','prefix','escalation')
POOL = np.array([.0370,.1345,.115,.1375,1.215,1.23])
CAP = np.array([.0378,.137,.1185,.141,1.24,1.26])


def metrics(loss):
    result = np.mean(loss,axis=0)
    result[:4] = np.sqrt(result[:4])
    return result


def main():
    start = time.monotonic()
    log, families, summary = [], {}, {}
    digest = hashlib.sha256()
    def record(family,key,ok,details=None):
        f = families.setdefault(family,dict(total=0,**{'pass':0,'fail':0}))
        f['total'] += 1
        f['pass' if ok else 'fail'] += 1
        log.append({'family':family,'id':key,'pass':bool(ok),'details':details or {}})

    def gate(name,values,limits):
        good = values<=limits
        record('gates',name,good.all(),{
            k:dict(value=v,limit=l,headroom=100*(1-v/l),passed=bool(ok))
            for k,v,l,ok in zip(AXES,values,limits,good)})

    def call(op,arg):
        proc.stdin.write(json.dumps((op,arg))+'\n')
        proc.stdin.flush()
        data = proc.stdout.readline(100000)
        if not data.endswith('\n'):
            raise RuntimeError('worker stopped or malformed output in '+op)
        digest.update(data.encode())
        return json.loads(data)

    def step(doc,repeat=False):
        request = dict(doc,history=history,ledger=ledger)
        result = call('decode',request)
        if repeat and result!=call('decode',request):
            raise ValueError('non-deterministic output')
        scores = evaluate(doc,tables(doc),result,law,ledger)
        history.append(doc)
        return scores

    model = RelationExtractor()
    proc = subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,cwd='/workspace')
    try:
        empty = {'entities':{}}
        record('integration','fixed_head_reader_and_empty',call('legacy',[empty,empty]))
        for name,a,b,expected in generate_audit_unit_cases():
            assert reference_audit_counts(a,b)==expected
            record('audit',name,call('legacy',[a,b]) and call('audit',[a,b])==expected)
        for name,doc in generate_boundary_decode_cases(extract,model,tokenize):
            history, ledger, law = [], [[0]*4 for _ in range(16)], Law()
            step(doc,True)
            record('boundary',name,True)
        all_loss = []
        for r,(name,*_) in enumerate(REGIMES):
            losses = []
            for k in range(REPS):
                history, ledger, law = [], [[0]*4 for _ in range(16)], Law()
                for i,packet in enumerate(stream(SEED,r,k)):
                    doc = extract(packet,model)
                    validate_contract_packet(doc,tokenize)
                    losses.append(step(doc,k==0 and i==3))
                record('stream',f'{name}_{k}',True)
            gate(name,metrics(losses),CAP)
            all_loss.extend(losses)
        gate('pooled',metrics(all_loss),POOL)
        proc.stdin.close()
        if proc.wait()!=0 or proc.stdout.read():
            raise RuntimeError('abnormal worker termination')
    except Exception:
        record('integration','execution',False,{'error':traceback.format_exc()})
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    peaks = [resource.getrusage(i).ru_maxrss for i in (0,-1)]
    record('integration','rss',sum(peaks)<=3*1024**2,{'peak_kib':peaks})
    summary.update(digest=digest.hexdigest(),seed=SEED)
    _write_outputs(log,families,time.monotonic()-start,summary)


if __name__=='__main__':
    main()
