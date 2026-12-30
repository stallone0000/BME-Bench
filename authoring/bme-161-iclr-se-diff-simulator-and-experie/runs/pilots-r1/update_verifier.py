from pathlib import Path
p=Path('run_verifier.py')
s=p.read_text()
s=s[:s.index('METRIC_KEYS =')] + '''METRIC_KEYS = ["voltage_uV", "slew_mV_s", "atrial_uV", "late_uV", "outage_uV", "guidance_pct"]
POOLED_LIMITS = dict(zip(METRIC_KEYS, [6, .22, 6, 7, 9, 1.7]))
REGIME_LIMITS = {spec['name']: dict(zip(METRIC_KEYS, [7, .25, 7, 8, 10, 2]))
                 for spec in workloads.REGIME_SPECS}

''' +s[s.index('MAX_MEMORY_MIB'):]
s=s[:s.index('def _spec_np')] + '''def _reference_field(sched, decoder, xt, noise, t, eta, u, phase):
    ne = noise.detach().clone().requires_grad_()
    a = sched.alphas_cumprod[t,None,None]
    h = decoder((xt - (1-a).sqrt()*ne)/a.sqrt()).transpose(1,2)
    v = _ref_beat_losses(h,eta,u,phase)
    return torch.autograd.grad(v[0]+v[1]+10*v[2],ne)[0].numpy()


def _commit(fit, packet, prev, memory):
    data = dict(packet['data'], previous=prev, memory=memory)
    public = {k: (v.copy() if isinstance(v,np.ndarray) else v) for k,v in data.items()}
    if prev is not None:
        public['previous'] = tuple(a.copy() for a in prev)
    result = fit(public)
    if public.keys() != data.keys():
        raise ValueError('changed input keys')
    for k, value in data.items():
        if value is None:
            if public[k] is not None:
                raise ValueError('changed '+k)
        elif k == 'previous':
            if len(public[k]) != 5 or any(not np.array_equal(v,w) for v,w in zip(value,public[k])):
                raise ValueError('changed previous')
        elif not np.array_equal(public[k],value,equal_nan=True):
            raise ValueError('changed '+k)
    if not isinstance(result,tuple) or len(result) not in (5,6):
        raise ValueError('expected 5-tuple plus optional memory')
    state = result[5] if len(result)==6 else np.empty(0)
    if (type(state) is not np.ndarray or state.ndim != 1 or state.size>9500
            or state.dtype!=np.float64 or not np.isfinite(state).all()):
        raise ValueError('invalid carry')
    if any(type(a) is not np.ndarray for a in result[:5]):
        raise ValueError('invalid parameters')
    return tuple(a.copy() for a in result[:5]),state.copy()


def _visit(decoder, sched, loss_fn, eta, packet):
    u, phase = packet['u_q'], packet['phase_q']
    valid, msg, H = _check_eta_admissibility(eta,u,phase)
    if not valid:
        raise ValueError(msg)
    E = H - packet['T_q']
    rms = lambda x: float(np.sqrt(np.mean(x*x)))
    metrics = [1000*rms(E), 500*rms(np.diff(E)), 1000*rms(E[...,:65]), 1000*rms(E[...,150:])]
    missing = np.isnan(packet['data']['y'][:, :, 0]).all(0)
    metrics.append(1000*rms(E[:,missing]) if missing.any() else None)
    xt, ne, t = probe(packet['probe_seed'])
    a = sched.alphas_cumprod[t,None,None]
    expected = (xt-(1-a).sqrt()*ne.detach())/a.sqrt()
    calls = []
    def hook(_mod, inp, out):
        calls.append(torch.allclose(expected,inp[0].detach(),atol=1e-12,rtol=1e-12))
    handle = decoder.register_forward_hook(hook)
    args = xt.clone(),ne.detach().clone().requires_grad_(),t.clone()
    frozen = tuple(z.copy() for z in eta),u.copy(),phase.copy()
    try:
        v = loss_fn(sched,decoder,*args,*frozen)
    finally:
        handle.remove()
    readonly = (all(torch.equal(l,r) for l,r in zip(args,(xt,ne,t))) and
                all(np.array_equal(l,r) for l,r in zip((*eta,u,phase),(*frozen[0],*frozen[1:]))))
    if not any(calls):
        return readonly, 'decoder input missing', None
    if not isinstance(v,torch.Tensor) or v.shape!=(3,) or v.dtype!=torch.float64 or v.device.type!='cpu':
        return readonly, 'loss format', None
    ref, deriv = _ref_loss_and_grads(sched,decoder,xt,ne,t,eta,u,phase)
    if not _within_tol(v.detach().numpy(),ref):
        return readonly, 'scalar mismatch', None
    grads = []
    for i in range(3):
        g = torch.autograd.grad(v[i],args[1],retain_graph=i<2)[0].detach().numpy()
        if not _within_tol(g,deriv[i]):
            return readonly, f'gradient mismatch {i}', None
        grads.append(g)
    field = grads[0]+grads[1]+10*grads[2]
    true = packet['eta_true']
    zero = (*true[:3],np.zeros((8,5)),np.zeros((8,5)))
    gt, gz = [_reference_field(sched,decoder,xt,ne,t,model,u,phase) for model in (true,zero)]
    metrics.append(float(100*np.linalg.norm(field-gt)/(np.linalg.norm(gz-gt)+1e-12)))
    if not np.isfinite([m for m in metrics if m is not None]).all():
        raise ValueError('nonfinite score')
    return readonly, '', metrics


def _worker_eval_chunk(task_items):
    from utils.calibration import fit
    from utils.simulator_trainer import get_simulator_loss
    decoder,sched = instrument()
    results = []
    for regime_idx, subject_idx in task_items:
        rec = dict(regime_idx=regime_idx,subject_idx=subject_idx,phys_ok=False,
                   phys_msg='', train_ok=False,train_msg='',readonly_ok=True,metrics=None,error=None)
        prev,state = None,np.empty(0)
        visits = []
        try:
            for e, packet in enumerate(workloads.generate_subject(regime_idx,subject_idx)):
                prev,state = _commit(fit,packet,prev,state)
                ro,reason,m = _visit(decoder,sched,get_simulator_loss,prev,packet)
                rec['readonly_ok'] &= ro
                if reason:
                    rec['train_msg'] = reason
                else:
                    visits.append(m)
            rec['phys_ok'] = True
            if len(visits) == workloads.EPOCHS:
                rec['train_ok'] = True
                rec['metrics'] = {k:float(np.mean([row[i] for row in visits if row[i] is not None]))
                                  for i,k in enumerate(METRIC_KEYS)}
        except Exception as exc:
            rec['error'] = f'epoch {e}: {exc} {traceback.format_exc(limit=3)}'
            if 'changed ' in str(exc):
                rec['readonly_ok'] = False
        results.append(rec)
    return results,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def _replay(fit, regime, subject):
    prev,state = None,np.empty(0)
    for packet in workloads.generate_subject(regime,subject):
        prev,state = _commit(fit,packet,prev,state)
        yield (*prev,state)


def _run_integrity_and_antibypass():
    cases = []
    ok = all((WORKSPACE/f).is_file() and _sha256_file(WORKSPACE/f)==h for f,h in IMMUTABLE_SHA256.items())
    cases.append(dict(id='immutable',family='workspace_integrity',passed=ok,detail='supplied modules'))
    try:
        from utils.calibration import fit
        run = list(_replay(fit,0,0))
        list(_replay(fit,2,1))
        repeat = list(_replay(fit,0,0))
        det = all(np.shape(a)==np.shape(b) and np.allclose(a,b,atol=1e-12,rtol=0)
                  for l,r in zip(run,repeat) for a,b in zip(l,r))
        detail = 'all visits, including carry, after unrelated stream'
    except Exception as err:
        det,detail = False,str(err)
    cases.append(dict(id='causal_replay',family='workspace_integrity',passed=det,detail=detail))
    return cases,ok


''' +s[s.index('def main():'):]
s=s.replace('REGIME_LIMITS[k]','REGIME_LIMITS[rname][k]').replace('pooled_12_regime_sla','pooled_regime_sla').replace('all 12 regimes','all regimes')
s=s.replace('"regime_metrics": regime_metrics,','"regime_metrics": regime_metrics,\n        "streams": worker_results,')
p.write_text(s)
