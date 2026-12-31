from pathlib import Path
p=Path('tests/generator.py')
s=p.read_text()
def sub(start,end,val):
 global s
 i=s.index(start);j=s.index(end,i)
 s=s[:i]+val+s[j:]
sub('"""','from __future__','"""Paired angiographic tree phantoms with scanner-frame beam artifacts."""\n')
sub('# Exact acceptance','def gaussian_kernel',Path(__file__).with_name('spec').read_text())
sub('    block_shifts =','    d_true =','    block_shifts = rng.integers(-3,4,6)\n')
s=s.replace('0.035, 0.052','0.016, 0.029')
sub('    r1_ref = r1_ref +','    k_idx','')
s=s.replace('    radius = np.stack','''    # Independent readout noise follows resampling, including in guards.
    r1_shifted = np.maximum(.4,r1_shifted * rng.normal(1.,spec.rad_white_err,r0.shape))
    radius = np.stack''')
sub('    F = np.zeros','    F_full =','''    F = np.zeros((e,32)) if all_clear else clot_fields(rng,spec,level,block_id,force_complete_occ)
    ray, artifact = band_artifact(rng,e,spacing,spec.band_amp)

''')
s=s.replace('    hu = np.stack([A_blur0, A_shift1], axis=1)','    hu = np.stack([A_blur0, A_shift1], axis=1) + artifact')
s=s.replace('        "hu": raw','        "ray": raw["ray"][perm].copy(),\n        "hu": raw').replace('        "hu": hu','        "ray": ray,\n        "hu": hu').replace('base_seed: int = 20260297','base_seed: int = BASE_SEED')
s+='\nLIMITS = {k:dict.fromkeys(AXES,1.) for k in REGIME_SPECS}\nPOOLED_LIMITS = dict.fromkeys(AXES,1.)\n'
p.write_text(s)
