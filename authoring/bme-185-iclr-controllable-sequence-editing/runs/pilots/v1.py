"""Independent adversarial hidden verifier for paired laboratory reconstruction."""

import ast
import hashlib
import json
import os
import resource
import sys
import time
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from hidden_cohorts import (MODEL_PREFIX_SHA256, MODEL_SUFFIX_SHA256, PANEL_SHA256,
                            load_ref_model, ref_simulate, REGIMES, study, N, H, K, E)
WORKSPACE = Path(os.environ.get("VERIFY_WORKSPACE", "/workspace"))
LOG_DIR = Path(os.environ.get("VERIFY_LOG_DIR", "/logs/verifier"))
MAX_RSS_MIB = 3072.0
FORBIDDEN_SHADOW_METHODS = {
    "__init__",
    "extract_pad_mask",
    "extract_date_by_index",
    "calc_time_delta",
    "encode_inputs",
    "inference_edit",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def snapshot_batch(batch: dict) -> dict[str, bytes]:
    return {k: (v.shape,v.dtype,np.ascontiguousarray(v).tobytes()) for k, v in batch.items()}


def check_batch_unmodified(batch: dict, snap: dict[str, bytes]) -> str | None:
    if set(batch.keys()) != set(snap.keys()):
        return "Input batch dictionary keys were mutated"
    for k, old_bytes in snap.items():
        v = batch[k]
        if not isinstance(v, np.ndarray):
            return f"Input batch[{k!r}] is no longer a NumPy array"
        if (v.shape,v.dtype,np.ascontiguousarray(v).tobytes()) != old_bytes:
            return f"Input batch[{k!r}] was mutated in place"
    return None


def snapshot_model_params(net: torch.nn.Module) -> dict[str, bytes]:
    return {name: p.detach().cpu().contiguous().numpy().tobytes() for name, p in net.named_parameters()}


def check_model_intact(net: torch.nn.Module, param_snap: dict[str, bytes], hook_id: int) -> str | None:
    if any(layer.training for layer in net.modules()):
        return "Model switched out of eval mode"
    if hook_id not in getattr(net.concept_act, "_forward_hooks", {}):
        return "Rate activation hook on concept_act was removed or tampered with"
    cur_names = []
    for name, p in net.named_parameters():
        cur_names.append(name)
        if p.device.type != "cpu":
            return f"Parameter {name} moved off CPU"
        if p.dtype != torch.float64:
            return f"Parameter {name} dtype changed from float64 to {p.dtype}"
        if p.requires_grad:
            return f"Parameter {name} has requires_grad=True"
        if name not in param_snap:
            return f"Unexpected extra parameter {name}"
        if p.detach().cpu().contiguous().numpy().tobytes() != param_snap[name]:
            return f"Frozen parameter {name} was modified"
    if set(cur_names) != set(param_snap.keys()):
        return "Parameter set of LabModel changed"
    return None


def check_artifact_and_marker_integrity() -> tuple[bool, dict]:
    panel_path = WORKSPACE / "panel.npz"
    model_path = WORKSPACE / "model.py"
    if not panel_path.is_file():
        return False, {"error": "Missing /workspace/panel.npz"}
    if not model_path.is_file():
        return False, {"error": "Missing /workspace/model.py"}

    panel_hash = sha256_bytes(panel_path.read_bytes())
    if panel_hash != PANEL_SHA256:
        return False, {"error": f"panel.npz modified (sha256={panel_hash})"}

    raw = model_path.read_bytes()
    if raw.count(b"# BEGIN EXTENSION") != 1 or raw.count(b"# END EXTENSION") != 1:
        return False, {"error": "model.py must contain # BEGIN EXTENSION and # END EXTENSION exactly once"}

    lines = raw.splitlines(keepends=True)
    b_idx = [i for i, ln in enumerate(lines) if ln.strip() == b"# BEGIN EXTENSION"]
    e_idx = [i for i, ln in enumerate(lines) if ln.strip() == b"# END EXTENSION"]
    if len(b_idx) != 1 or len(e_idx) != 1 or b_idx[0] >= e_idx[0]:
        return False, {"error": "Extension markers must appear on their own lines in valid order"}

    prefix = b"".join(lines[: b_idx[0] + 1])
    suffix = b"".join(lines[e_idx[0] :])
    if sha256_bytes(prefix) != MODEL_PREFIX_SHA256:
        return False, {"error": "Bytes before # BEGIN EXTENSION were modified"}
    if sha256_bytes(suffix) != MODEL_SUFFIX_SHA256:
        return False, {"error": "Bytes after # END EXTENSION were modified"}

    # AST check: ensure extension region does not shadow frozen LabModel methods
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except Exception as exc:
        return False, {"error": f"Failed to parse model.py AST: {exc}"}

    lab_classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "LabModel"]
    if len(lab_classes) != 1:
        return False, {"error": "Expected exactly one LabModel class definition"}
    method_counts: dict[str, int] = {}
    for node in lab_classes[0].body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            method_counts[node.name] = method_counts.get(node.name, 0) + 1
    for mname in FORBIDDEN_SHADOW_METHODS:
        if method_counts.get(mname, 0) != 1:
            return False, {"error": f"Frozen LabModel method {mname!r} was shadowed or duplicated"}

    return True, {"panel_sha256": panel_hash, "prefix_ok": True, "suffix_ok": True, "ast_ok": True}


def validate_reconstruct_output(res, N: int, T: int, K: int) -> tuple[bool, str | None, np.ndarray | None, np.ndarray | None]:
    if type(res) is not tuple or len(res) != 2:
        return False, f"reconstruct must return a 2-tuple, got {type(res).__name__}", None, None
    u, s = res
    if type(u) is not np.ndarray or type(s) is not np.ndarray:
        return False, f"reconstruct outputs must be exact np.ndarray, got ({type(u).__name__}, {type(s).__name__})", None, None
    if u.dtype != np.float64 or s.dtype != np.float64:
        return False, f"reconstruct dtypes must be float64, got ({u.dtype}, {s.dtype})", None, None
    if u.shape != (N, T, 3) or s.shape != (N, K):
        return False, f"reconstruct shapes mismatch: got ({u.shape}, {s.shape}), expected ({(N, T, 3)}, {(N, K)})", None, None
    if not np.isfinite(u).all() or not np.isfinite(s).all():
        return False, "reconstruct returned non-finite values", None, None
    u_min, u_max = float(u.min()), float(u.max())
    if u_min < -0.55 or u_max > 0.55:
        return False, f"edit estimates out of [-0.55, 0.55]: [{u_min:.6g}, {u_max:.6g}]", None, None
    s_min, s_max = float(s.min()), float(s.max())
    if s_min < -1.0 - 1e-10 or s_max > 1.0 + 1e-10:
        return False, f"state estimates out of [-1, 1]±1e-10: [{s_min:.12g}, {s_max:.12g}]", None, None
    return True, None, u, s


def validate_simulate_output(
    net,
    batch: dict,
    edits: np.ndarray,
    hook_state: dict,
    param_snap: dict[str, bytes],
    hook_id: int,
) -> tuple[bool, str | None, np.ndarray | None, float]:
    N, T, _ = edits.shape
    b_snap = snapshot_batch(batch)
    e_snap = np.ascontiguousarray(edits).tobytes()
    hook_state["rows"] = 0
    hook_state["calls"] = 0

    try:
        y = net.simulate(batch, edits)
    except Exception as exc:
        return False, f"simulate raised {type(exc).__name__}: {exc}", None, float("nan")

    if hook_state["rows"] < N * T:
        return (
            False,
            f"Rate activation hook observed only {hook_state['rows']} rows (< N*T={N * T}); inference_edit bypassed",
            None,
            float("nan"),
        )
    mut_err = check_batch_unmodified(batch, b_snap)
    if mut_err is not None:
        return False, mut_err, None, float("nan")
    if edits.shape!=(N,T,3) or edits.dtype!=np.float64 or np.ascontiguousarray(edits).tobytes() != e_snap:
        return False, "Input edits array was mutated in place during simulate", None, float("nan")
    m_err = check_model_intact(net, param_snap, hook_id)
    if m_err is not None:
        return False, m_err, None, float("nan")

    if type(y) is not np.ndarray:
        return False, f"simulate output must be exact np.ndarray, got {type(y).__name__}", None, float("nan")
    if y.dtype != np.float64:
        return False, f"simulate dtype must be float64, got {y.dtype}", None, float("nan")
    if y.shape != (N, T, 8):
        return False, f"simulate shape mismatch: got {y.shape}, expected {(N, T, 8)}", None, float("nan")
    if not np.isfinite(y).all():
        return False, "simulate returned non-finite values", None, float("nan")
    y_min, y_max = float(y.min()), float(y.max())
    if y_min < 0.20 or y_max > 4.00:
        return False, f"simulate outputs outside [0.20, 4.00]: [{y_min:.6g}, {y_max:.6g}]", None, float("nan")

    return True, None, y.copy(), 0.


def run_reconstruct_checked(net, batch: dict, N: int, T: int, K: int, param_snap: dict[str, bytes], hook_id: int):
    b_snap = snapshot_batch(batch)
    try:
        res = net.reconstruct(batch)
    except Exception as exc:
        return False, f"reconstruct raised {type(exc).__name__}: {exc}", None, None
    mut_err = check_batch_unmodified(batch, b_snap)
    if mut_err is not None:
        return False, mut_err, None, None
    m_err = check_model_intact(net, param_snap, hook_id)
    if m_err is not None:
        return False, m_err, None, None
    return validate_reconstruct_output(res, N, T, K)


def peak_rss_mib() -> float:
    # Linux ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


# Keep the candidate and all mutable candidate state in a different process.
def worker(pipe):
    try:
        sys.path.insert(0,str(WORKSPACE))
        import model
        net=model.load_model()
        snap=snapshot_model_params(load_ref_model(WORKSPACE/'panel.npz'))
        counter={}
        def observe(module, obj, result):
            counter['rows']+=result.shape[0]
            counter['calls']+=1
        handle=net.concept_act.register_forward_hook(observe)
        while True:
            message=pipe.recv()
            if message is None: return
            b,edits=message
            counter.update(rows=0,calls=0)
            if edits is None:
                n,t,_=b['keep'].shape
                ok,err,u,s=run_reconstruct_checked(net,b,n,t,b['bias'].shape[-1],snap,handle.id)
                result=(u,s)
            else:
                ok,err,result,_=validate_simulate_output(net,b,edits,counter,snap,handle.id)
            if not ok: raise ValueError(err)
            if net.concept_act._forward_hooks.get(handle.id) is not observe:
                raise ValueError('activation hook changed')
            pipe.send((None,result,peak_rss_mib()))
    except Exception as exc:
        pipe.send((f'{type(exc).__name__}: {exc}',None,peak_rss_mib()))

AXES=('increment','direct','indirect','contrast','bridge')
LIMITS={
    'standard':(.0291,.0200,.00156,.00925,.319),
    'retention':(.0299,.0205,.00165,.00945,.319),
    'exchange':(.0307,.0213,.00172,.00965,.319),
    'pooled':(.0290,.0199,.00159,.00918,.316),
}

def rms(z):
    return float(np.mean(np.square(z))**.5)

def main(seed):
    started=time.monotonic()
    cases=[]
    peak=0.
    errmax=0.
    def check(name,family,ok=True,**details):
        cases.append(dict(name=name,family=family,passed=bool(ok),metrics=details))
    def score(name,scores,group):
        for metric,value,limit in zip(AXES,scores,LIMITS[group]):
            check(name+'_'+metric,name,value<=limit,value=value,limit=limit,
                  headroom_pct=100*(1-value/limit))
    def call(b,w=None):
        nonlocal peak,errmax
        pipe.send((b,w))
        err,result,rss=pipe.recv()
        peak=max(peak,rss)
        if err: raise ValueError(err)
        if peak>MAX_RSS_MIB: raise ValueError('worker exceeded memory limit')
        if w is not None:
            ref=ref_simulate(net,b['history'],b['calendar'],b['condition'],w)
            error=float(abs(ref-result).max())
            if not error<=1e-7: raise ValueError(f'replay discrepancy {error}')
            errmax=max(errmax,error)
        return result
    def probe(r):
        b,_=next(study(net,seed,r,probe=True))
        u,s=call(b)
        return u,s,call(b,u),call(b,u*b['keep'])
    ctx=mp.get_context('spawn')
    pipe,remote=ctx.Pipe()
    proc=ctx.Process(target=worker,args=(remote,))
    proc.start()
    remote.close()
    current='integrity'
    try:
        ok,detail=check_artifact_and_marker_integrity()
        if not ok: raise ValueError(detail)
        check(current,'probes',**detail)
        net=load_ref_model(WORKSPACE/'panel.npz')
        current='repeatability'
        first=probe(0)
        probe(2)
        delta=max(float(abs(x-y).max()) for x,y in zip(first,probe(0)))
        if not delta<=1.e-10: raise ValueError('nondeterministic results')
        check(current,'probes',difference=delta)
        current='explicit_edits'
        b,_=next(study(net,seed,3,probe=True))
        w=np.linspace(-.15,.15,b['keep'].size).reshape(b['keep'].shape)
        call(b,w)
        call(b,-w)
        check(current,'probes',replay=errmax)
        pooled=[]
        for r,name in enumerate(REGIMES):
            current=name+'_commit'
            v=np.empty((N,H*E,3))
            s=np.empty((N,K*E))
            for e,(b,truth) in enumerate(study(net,seed,r)):
                uhat,shat=call(b)
                v[:,e*H:(e+1)*H]=uhat[:,-H:]
                s[:,e*K:(e+1)*K]=shat[:,-K:]
            P,Q=call(b,v),call(b,b['keep']*v)
            check(current,name,replay=errmax)
            u,y,alt,state,_=truth
            logerr=np.log(P/y)
            scores=[rms(np.diff(v-u,axis=1)),rms(logerr[:,:,:3]),rms(logerr[:,:,3:]),
                    rms(np.log(P/Q)-np.log(y/alt)),rms(s-state)]
            group='exchange' if b['exchange'].max()>.23 else 'retention' if b['retain'].max()>.30 else 'standard'
            score(name,scores,group)
            pooled.append(scores)
            if (np.array(scores)>5*np.array(LIMITS[group])).any(): break
        if len(pooled)==len(REGIMES):
            score('pooled',[rms(x) for x in zip(*pooled)],'pooled')
    except Exception as exc:
        check(current,'hard',False,error=f'{type(exc).__name__}: {exc}')
    finally:
        try: pipe.send(None)
        except (BrokenPipeError,ConnectionError): pass
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join()
    elapsed=time.monotonic()-started
    check('resources','runtime',peak<=MAX_RSS_MIB and elapsed<=600 and proc.exitcode==0,
          worker_mib=peak,elapsed=elapsed,exit_code=proc.exitcode)
    families={}
    def totals(group):
        passed=sum(c['passed'] for c in group)
        return dict(total=len(group),**{'pass':passed,'fail':len(group)-passed})
    for key in dict.fromkeys(c['family'] for c in cases):
        families[key]=totals([c for c in cases if c['family']==key])
    reward=float(all(c['passed'] for c in cases) and len(cases)==4+6*len(REGIMES)+5)
    data=dict(counts=totals(cases),families=families,cases=cases,reward=reward)
    (LOG_DIR/'results.json').write_text(json.dumps(data,indent=2)+'\n')
    (LOG_DIR/'reward.txt').write_text(str(reward)+'\n')

if __name__=='__main__':
    main(int(sys.argv.pop()))
