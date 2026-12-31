from pathlib import Path
p=Path('tests/run_verifier.py')
s=Path('../../authoring/'+Path.cwd().name+'/round0/tests/run_verifier.py').read_text()
s=s.replace('Independent blind hidden verifier','Dual-encoding phantom evaluation')
def replace(a,b,v):
 global s
 s=s[:s.index(a)]+v+s[s.index(b,s.index(a)):]
replace('CASES_PER_REGIME','def make_disk_template', '''SEED = 7096214
CASES_PER_REGIME = 64

METRIC_NAMES = ("Field", "Secondary", "Wall", "Continuity", "Momentum", "Blind")
CONTRACT_LIMITS = {k: (1.,)*6 for k in ("R01","R02","R03","R04","R05","R06","Pooled")}


def regime(label, geom, profile, secondary, bg, wall, noise, venc, outliers, missing, gaps, timing, mix):
    return dict(label=label, geom_scale=geom, profile_scale=profile, secondary_scale=secondary,
                bg_scale=bg, wall_atten=wall, sigma_base=noise, venc=venc,
                p_out_static=outliers[0], p_out0=outliers[1], p_out1=outliers[2],
                miss0_rand=missing[0], miss1_rand=missing[1], n_gaps=gaps,
                timing=timing, mix=mix)


REGIME_CFGS = {
    "R01": regime("beat_discordance", 1, 1, 1, 1, .33, .118, .42,
                  (.10,.06,.05), (.11,.42), 2, .24, .10),
    "R02": regime("wall_partial_volume", 1, 1, 1, 1, .55, .115, .41,
                  (.10,.06,.06), (.12,.40), 2, .15, .17),
    "R03": regime("bulb_jet_alias", 1.35, 1.25, 1, 1.1, .37, .113, .34,
                  (.08,.05,.05), (.11,.37), 2, .17, .12),
    "R04": regime("vortex_and_block_loss", 1, 1, 1.42, 1, .32, .12, .43,
                  (.10,.06,.07), (.16,.56), 4, .16, .12),
    "R05": regime("drift_and_ghosts", 1, 1, 1, 1.7, .35, .122, .40,
                  (.20,.14,.13), (.11,.40), 2, .17, .13),
    "R06": regime("mixed_low_signal", 1.2, 1.1, 1.15, 1.35, .45, .139, .38,
                  (.14,.09,.09), (.15,.47), 3, .20, .15),
}


''')
s=s.replace('rng.uniform(0.50, 0.78)','rng.uniform(0.54, 0.72)').replace('rng.uniform(-0.14, 0.14)','rng.uniform(-0.11, 0.11)')
# Add smooth localized helical motion independent of the long axis harmonics
s=s.replace('    u_local = np.zeros', '''    focus = rng.uniform(-.52, .52)
    length = rng.uniform(.24, .46)
    bump = np.exp(-.5*((s-focus)/length)**2)
    extra = rng.normal(size=7)*w_amp*.28
    W_z += bump[:, None]*extra
    dW_z -= (bump*(s-focus)/(L*length**2))[:, None]*extra
    P_z += bump[:, None]*rng.normal(size=6)*psi_amp*.38

    u_local = np.zeros''')
s=s.replace('1.0 - cfg["wall_atten"]','0.86 - cfg["wall_atten"]').replace('0.30, 1.05','0.30, 0.95').replace('0.32 * np.median(sigma)','0.062 * np.median(sigma)')
replace('    y0 = gain', '    miss0 = wall', '''    high = float(rng.uniform(.87, 1.08))
    half_period = np.array([venc, high])
    slab = section // 5
    # Separate, gated acquisitions. Abrupt changes in relative peak flow
    # and moving-spin contribution at slab boundaries.
    timing = 1 + cfg["timing"]*rng.uniform(.48, 1., (5,2))*rng.choice([-1,1], (5,2))
    bias = cfg["mix"]*rng.uniform(.45, 1., (5,2))*rng.choice([-1,1], (5,2))
    frac = np.clip(gain[:,None] + bias[slab], .18, .98)
    phase = np.pi/half_period[None,:,None]
    fluid = np.exp(1j*phase*timing[slab,:,None]*v_clean[:,None,:])
    signal = np.exp(1j*phase*bg_lumen[:,None,:])*(1+frac[:,:,None]*(fluid-1))
    int_idx = np.flatnonzero(~wall)
    for channel, prob in enumerate((cfg["p_out0"], cfg["p_out1"])):
        bad = rng.choice(int_idx, size=round(prob*len(int_idx)), replace=False)
        # Corrupted vectors retain plausible amplitudes.
        signal[bad,channel] *= np.exp(1j*rng.uniform(-np.pi,np.pi,(len(bad),3)))
    signal += sigma[:,None,None]*(rng.normal(size=signal.shape)+1j*rng.normal(size=signal.shape))
    measure = np.angle(signal)/phase
    magnitude = np.abs(signal)
''')
replace('        gap_rad =','    data = SimpleNamespace(','''        in_gap = d < rng.uniform(.00165,.00225)
        miss0 |= in_gap
        miss1 |= in_gap
    missing = np.stack((miss0, miss1), axis=1)
    measure[missing] = np.nan
    magnitude[missing] = np.nan

''')
s=s.replace('        measure=measure,','        measure=measure, magnitude=magnitude, slab=slab, high=high,')
s=s.replace('    return [field_err, sec_err, wall_err, cont_err, mom_err]', '''    blind = ~data.wall & np.isnan(data.measure[:,:,0]).all(axis=1)
    blind_err = float(np.sqrt(np.mean(np.sum(e[blind]**2,axis=1)/U_i[blind]**2)))
    return [field_err, sec_err, wall_err, cont_err, mom_err, blind_err]''')
s=s.replace('12 regimes x 32','6 regimes x 64').replace('94100 + 100 * r_idx','SEED + 100 * r_idx').replace('R06[0], R12[0]', 'R03[0], R06[0]').replace('"R01", "R06", "R12"','"R01", "R03", "R06"').replace('"R01", "R05", "R08", "R12"','"R01", "R02", "R04", "R06"').replace('for i in range(5)', 'for i in range(len(METRIC_NAMES))')
replace('def wrap_venc','def random_rotation','')
p.write_text(s)
