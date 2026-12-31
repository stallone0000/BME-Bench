from pathlib import Path
here=Path(__file__).resolve().parent
t=here.parents[2]/'tasks'/here.parent.name
p=t/'tests/hidden_grader.py'
s=p.read_text()
s=s.replace('        tp = trilinear_sample_field_f64(t_true, p_t)  # [N, 3]\n        q_pts = p_t + tp','''        # Bulk matrix shear in the tissue frame is shared by both colors.
        # Evaluate the same field at both lists of fractional bead positions.
        u = p_t / p_t.new_tensor([w-1,h-1,d-1])
        window = torch.sin(torch.pi*u).prod(dim=-1,keepdim=True)
        embedded = p_t + window * (translation + (u-.5) @ shear)
        q_pts = embedded + trilinear_sample_field_f64(t_true, embedded)''')
s=s.replace('    labels = np.empty', '''    # Smooth relative motion of the fiducial-bearing matrix before transport.
    matrix_rng = np.random.default_rng(cfg.seed+80593)
    axes = np.array([1.,1.,.55])
    shear = matrix_rng.normal(size=(3,3))
    shear /= np.linalg.norm(shear,axis=0)
    drift = matrix_rng.normal(size=3)
    drift /= np.linalg.norm(drift)
    strength = .8 + .4*((cfg.pair_id*7)%12)/11
    translation = t_true.new_tensor(.66*strength*axes*drift)
    shear = t_true.new_tensor(1.48*strength*axes*shear)
    labels = np.empty''')
s=s.replace('        (33, 37, 57),','        (33, 37, 57),')
s=s.replace('    # 1. Common stage','    # 1. Common stage')
s=s.replace('n_slips = int(rng.integers(1, 3))','n_slips = 1 + (cfg.pair_id+c)%2')
s=s.replace('if rng.random() < 0.55:', 'if (cfg.pair_id+c)%2:')
s=s.replace('        if high_prec:\n            base_xy', '        if high_prec:\n            base_xy')
s=s.replace('        dim_boost =', '''        # Counterbalance localization precision across the depth/shape strata.
        level = ((5*cfg.pair_id + 3*c)%12 + rng.random())/12
        base_xy = ((.034+.014*level) if high_prec else (.048+.020*level))*ch_mult
        base_z = ((.030+.014*level) if high_prec else (.042+.018*level))*ch_mult
        dim_boost =''')
i=s.index('        if high_prec:\n            base_xy')
s=s[:i]+s[s.index('        # Counterbalance',i):]
s=s.replace('    pad_xy = 12','    pad_xy = 11')
p.write_text(s)
