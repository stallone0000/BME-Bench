from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
source=a.parents[1]/'easy-pool'/(a.name+'__round-0')
s=(source/'environment/run.py').read_text()
s=s.replace('Each record is an independent phantom.', 'One commissioning packet followed by causal updates.')
s=s.replace("    d,a = net.calibrate(case,k)","    return (args,k,*predict(net,case,k))\n\ndef predict(net,case,k):\n    d,a = net.calibrate(case,k)").replace('    return args,k,d,a,v','    return d,a,v')
s=s.replace('        args,k,d,a,v=execute(net,case)\n        for x in args:\n            tx.write(x.detach().contiguous().numpy().tobytes())\n        for x in k,d,a,v:', '''        if case["epoch"] == 0:
            initial=case
            args,k,d,a,v=execute(net,initial)
            for x in args:
                tx.write(x.detach().contiguous().numpy().tobytes())
            tx.write(k.tobytes())
        else:
            d,a,v=predict(net,{**initial, **case},k)
        for x in d,a,v:''')
(t/'environment/run.py').write_text(s)
s=(source/'environment/smoke.py').read_text().replace('return dict(ff=', '''return dict(epoch=np.array(0), response=np.zeros((32,16)), shocks=np.zeros((8,8)),
                ff=''')
(t/'environment/smoke.py').write_text(s)
s=(source/'tests/verify.py').read_text()
def between(x,y,new):
    global s
    i=s.index(x)
    s=s[:i]+new+'\n\n'+s[s.index(y,i):]
between('# Scoring ceilings','# Physical constants','''METRICS = ("commission", "delay", "log_tx", "field", "half_max", "exposure")
ROOT_SEED = 582370146
SESSIONS = 48
STEPS = 8
# limits
LIMITS = np.ones((7, 6))
# end limits''')
between('# 12 distinct','def sha256_bytes','''# label, commissioning delay, tissue, orientation, monitor slots,
# contact retention, creep retention, new jitter, readout noise, ringdown, settling, aperture
REGIMES = [
    ("oblique", "mod", False, True, 18, .86, .72, .023, .0025, .22, .25, .0),
    ("split", "bimodal", False, False, 18, .78, .83, .022, .0025, .25, .25, .0),
    ("shadow", "wrap", True, False, 20, .88, .69, .021, .0024, .20, .30, .14),
    ("late", "mod", False, False, 20, .81, .77, .025, .0023, .21, .07, .0),
    ("memory", "wrap", False, True, 20, .85, .88, .022, .0022, .39, .32, .0),
    ("dropout", "bimodal", True, True, 18, .75, .71, .023, .0022, .18, .32, .23),
]

def config(row):
    label, mode, heterog, tilted, *_ = row
    return dict(d_mode=mode, heterog=heterog, tilted=tilted, P=304, B=64, Q=4,
                ps=[.008,.009,.008], fs=[.0022,.0024,.0025],
                ff_amp=1., ff_w=5.2, ct=(.42,.68), a_range=(-.46,.26),
                ctr_s=55., imp_p=.09, slip_mode="uniform", base_mode="mod",
                burst_imp_mode="adversarial" if heterog else "uniform")''')
between('    if cfg["freq_flip_half"]','    # True calibration','')
between('        if cfg["apod"]','    pilot =','        return phases / 16')
between('    # Held-out requested','    # Synthesize noisy','    drive = drives(rng, Q, axis)')
s=s.replace('        stderr=subprocess.PIPE,','        stderr=None,\n        extra_groups=(),')
s=s.replace('    total_bytes = sum','    if case["epoch"] != 0:\n        specs = specs[8:]\n    total_bytes = sum')
s=s.replace('    return outs[:7]', '    if case["epoch"] != 0:\n        return None, None, *outs\n    return outs[:7]')
s=s.replace('    for i, (ca, ra) in enumerate(zip(cand_args, truth["ref_args"])):', '    for i, (ca, ra) in enumerate(zip(cand_args or [], truth["ref_args"])):')
s=s.replace('    if not np.isfinite(cand_K).all():','    if cand_K is None:\n        pass\n    elif not np.isfinite(cand_K).all():')
s=s.replace('5.5','5.5')
s=s.replace('d_mean =','d_mean =').replace(' < -5.5',' < -7.0').replace(' > 5.5',' > 7.0').replace('[-5.5, 5.5]','[-7, 7]').replace(' < -0.8',' < -1.5').replace(' > 0.55',' > 0.95').replace('[-0.8, 0.55]', '[-1.5, 0.95]')
s=s.replace('0.12 at','0.12 at')
between('    # 5. Compute','def write_outputs','''    p = cand_V.reshape(-1,1728)
    t = truth["truth_vol"].reshape(-1,1728)
    pm, tm = p.max(1), t.max(1)
    peak = np.max(abs(pm/tm - 1))
    if np.any(pm <= 0) or peak > 0.12:
        errors.append(f"peak guard {peak:.6g}")
    mp, mt = p >= pm[:,None]/2, t >= tm[:,None]/2
    dice_loss = 1 - 2*(mp & mt).sum(1)/(mp.sum(1)+mt.sum(1))
    norm = np.linalg.norm
    metrics = [norm(cand_D-truth["d_true"])/4, norm(cand_A-truth["a_true"])/4,
               np.mean(norm(p-t,axis=1)/norm(t,axis=1)), np.mean(dice_loss)]
    return errors, metrics, peak''')
s=s[:s.index('def main()')]
(t/'tests/verify.py').write_text(s)
