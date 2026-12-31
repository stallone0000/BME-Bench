"""A second panel of six combined stresses for private validation only.
Append to a disposable copy of hidden_cohorts.py. Preserve probes and grading.
"""
# Complementary stressors in order of the six scoring families.
changes = [
    dict(qual_depth_slope=.80, qual_amp=.78, prog_depth_sd=.45),
    dict(shared_swap_frac=.32, better_retain=.57, worse_retain=.24),
    dict(qual_amp=.70, qual_donor_sd=.42, cell_burst_prob=.035),
    dict(noisy_lib_frac=.19, prog_depth_sd=.55),
    dict(rho_range=(.64,.80), prog_anc_sd=.52),
    dict(anc_af_sd=.46, prog_anc_sd=.55, prog_depth_sd=.50),
]
for spec, extra in zip(REGIME_SPECS, changes, strict=True):
    spec.update(extra)
    spec['sigma_cell_range'] = tuple(1.14*x for x in spec['sigma_cell_range'])
    spec['sigma_state_range'] = tuple(.78*x for x in spec['sigma_state_range'])
