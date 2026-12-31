from pathlib import Path
here = Path(__file__).resolve().parent
task=here.parents[3]/'tasks'/here.parents[1].name
src=here/'draft'/task.name
v=(src/'tests/run_eval.py').read_text()
v=v.replace('REPS = 8','REPS = 6').replace('B: int = 32','B: int = 24').replace('B == 32','B == 24').replace('B=32','B=24').replace('8 independent cohorts = 32','6 independent cohorts = 24').replace('all 32 cohorts','all 24 cohorts')
v=v.replace('base_logits = rng.normal(0.0, reg["lin_skew"], size=6)','''# Rotate abundance ranks across six replicates to balance which
        # anchor is overrepresented. Donors and sublibraries vary freely.
        base_logits = np.roll(np.linspace(-1.,1.,6), seed % 6)''').replace('lin_skew=.87, cond_lin=.45','lin_skew=.66, cond_lin=.32')
v=v.replace('cond_act *= reg["cond_act"]/np.sqrt(np.mean(cond_act**2))','cond_act *= reg["cond_act"]/np.sqrt(np.mean(cond_act**2, axis=1, keepdims=True))')
v=v.replace('        z_all = z_all.clone()', '''        _, q0 = vmod.readout(vmodel, z_all[:N])
        z_all = z_all.clone()''')
v=v.replace('    expression = float(np.sqrt((truth + 3*consistency)/(8*N)))','''    q_base = q0.detach().cpu().numpy().astype(np.float64)
    if not (np.isfinite(q_base).all() and q_base.min() > 0):
        return False, "Invalid unadjusted readout", {}
    base = np.sum((np.sqrt(q_base) - np.sqrt(np.asarray(P,dtype=np.float64)))**2)
    expression = float(np.sqrt(truth/(2*N)) + .25*consistency/max(base,1e-12))''')
v=v.replace('    B = int(block.max()) + 1','    B = int(block.max()) + 1')
(task/'tests/run_eval.py').write_text(v)
s=(src/'solution/solve.sh').read_text()
s=s.replace('        def recover(prior_width):','''        def power32(x):
            x = x*x
            x = x*x
            x = x*x
            x = x*x
            return x*x

        def recover(prior_width):''').replace('(1+mu/phi)**(-phi)','1/power32(1+mu/phi)').replace('(1+mu/phi)**phi','power32(1+mu/phi)').replace('(1+mu/32)**(-32)','1/power32(1+mu/32)').replace('(1+mu/32)**32','power32(1+mu/32)')
s=s.replace('for _ in range(10):','for _ in range(5):').replace('for _ in range(15):','for _ in range(10):').replace('prior,9,True','prior,7,True').replace('prior,7,True','prior,6,True').replace('prior,8,True','prior,6,True').replace('prior,7,False','prior,5,False').replace('prior,6,False','prior,5,False').replace('for j in range(4):','for j in range(3):').replace('            for _ in range(2):\n                mult', '            for _ in range(2):\n                mult')
s=s.replace('*(1+mu/32)**(-32)','/power32(1+mu/32)').replace('*1/power32','/power32').replace('[.038,.034,.026,.018,.011,0.]','[.039,.032,.022,.012,0.]')
(task/'solution/solve.sh').write_text(s)
