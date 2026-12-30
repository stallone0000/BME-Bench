import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
from phantom import REGIMES, simulate
from worker import infer

ROOT = Path(__file__).resolve().parent
OUT = Path('/logs/verifier')
METRICS = ['r_ms','rr_ms','t_ms','wave_mv','cycle_mv']
POOL = [1.80,2.32,2.18,.025,.0054]
LOCAL = [2.17,2.70,2.52,.0349,.00645]
REPS = 9
TOTAL = len(REGIMES)*REPS
cases = []
families = {}


def prepare(tmp):
    source = tmp/'submission'
    trusted = tmp/'trusted'
    for dest in [source,trusted]:
        (dest/'nets').mkdir(parents=True)
    for name,(length,digest) in json.loads((ROOT/'fixed.json').read_text()).items():
        path = Path('/workspace/nets')/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 2**20:
            raise ValueError(f'invalid module {name}')
        data = path.read_bytes()
        editable = name in ('decoder.py','ODE_solver.py')
        fixed = data[:length] if editable else data
        if hashlib.sha256(fixed).hexdigest()!=digest:
            raise ValueError(f'changed immutable source {name}')
        (source/'nets'/name).write_bytes(data)
        (trusted/'nets'/name).write_bytes(fixed+(b'        pass\n' if editable else b''))
    sys.path.insert(0,str(trusted))
    return str(source)


def score(y,truth,n):
    from nets.readout import cycles, assemble
    r = y[:,0]
    if not (np.isfinite(y).all() and (r>=0).all() and (r<n).all()
            and (np.abs(y[:,1:])<=1).all() and (np.diff(r)>0).all()):
        raise ValueError('invalid coordinates or ordering')
    z, ref = cycles(y), cycles(truth)
    w,t = assemble(r,z,n)
    w0,t0 = assemble(truth[:,0],ref,n)
    delta = r-truth[:,0]
    ratio = z.max(axis=1)/ref.max(axis=1)
    errors = [5*np.abs(delta).mean(),5*np.abs(np.diff(delta)).mean(),
              5*np.abs(t-t0).mean(),np.sqrt(np.mean((w-w0)**2)),np.sqrt(np.mean((z-ref)**2))]
    bounds = [5*np.abs(delta).max(),5*np.diff(r).min(),ratio.min(),ratio.max()]
    passed = bounds[0]<=16 and bounds[1]>=450 and bounds[2]>=.84 and bounds[3]<=1.16
    return errors,dict(zip(['max_r_ms','min_rr_ms','min_ratio','max_ratio'],bounds)),bool(passed)


def aggregate(name,rows,expected,limits):
    if len(rows)!=expected:
        families[name] = dict(passed=False,error='missing recordings')
        return
    avg = np.mean(rows,axis=0)
    failed = [key for key,v,limit in zip(METRICS,avg,limits) if not v<=limit]
    families[name] = dict(passed=not failed and all(
        c['passed'] for c in cases if name=='pooled' or c['family']==name),
        errors=dict(zip(METRICS,avg)),failed_axes=failed)


def save():
    total = len(cases)
    passed = sum(c['passed'] for c in cases)
    ok = total==TOTAL and passed==TOTAL and len(families)==13 and all(f['passed'] for f in families.values())
    temp = OUT/'partial'
    temp.write_text(json.dumps(dict(counts=dict(total=total, **{'pass':passed,'fail':total-passed}),
                                    families=families,cases=cases),indent=2,allow_nan=False)+'\n')
    temp.replace(OUT/'results.json')
    if ok:
        (OUT/'reward.txt').write_text('1.0\n')


def main():
    source = prepare(Path(sys.argv[1]))
    all_rows = []
    for name in REGIMES:
        rows = []
        for rep in range(REPS):
            case = dict(family=name,rep=rep,passed=False)
            cases.append(case)
            try:
                args,truth = simulate(name,rep)
                y,rss = infer(source,args)
                errors,checks,passed = score(y,truth,args[0].shape[1])
                case.update(passed=passed,errors=dict(zip(METRICS,errors)),rss_kib=rss,**checks)
                rows.append(errors)
                all_rows.append(errors)
            except Exception as exc:
                case['error'] = str(exc)
                if len(cases)==1:
                    traceback.print_exc()
            save()
        aggregate(name,rows,REPS,LOCAL)
    aggregate('pooled',all_rows,TOTAL,POOL)
    save()


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        cases.append(dict(family='verification',passed=False,error=str(exc)))
        save()
