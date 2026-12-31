from pathlib import Path
p=Path("tests/workloads.py")
s=p.read_text()
s=s[:s.index('# Ten hidden')] + '''# Individual phantom designs. Replicates share the nominal cap and source
# calibration but redraw the entire signal and both archive paths.
REGIME_SPECS = [
    (0, "posterior_alpha", 29031, 6, 13, .36, .029, .055, .025, 6., "smooth", "alpha", "mod_post_front"),
    (1, "bilateral_burst", 29032, 6, 16, .33, .031, .052, .045, 9., "burst", "broad", "hard_hemi"),
    (2, "staggered_spindles", 29033, 8, 15, .36, .028, .050, .030, 7., "spindle", "spindle", "mod_stagger"),
    (3, "migrating_multiband", 29034, 10, 16, .36, .029, .052, .040, 7., "smooth", "multiband", "mod_drift"),
    (4, "chain_surge", 29035, 9, 18, .34, .032, .055, .045, 9., "surge", "multiband", "hard_chains"),
]
COHORT = 167827
REPLICATES = 3


''' + s[s.index('def generate_conformance'):]
for a,b in [('mod_alt_fc','mod_stagger'),('hard_multi_reg','mod_drift'),('hard_long','hard_chains')]:
 s=s[:s.index('    elif drop_mode == "'+a)] + s[s.index('    elif drop_mode == "'+b):]
s=s.replace('def build_recording(spec: Tuple, fw: ReferenceFirmware)', 'def build_recording(spec: Tuple, fw: ReferenceFirmware, replicate=0)')
s=s.replace('    for _ in range(40):','''    g.manual_seed(COHORT + 1009 * rid + replicate)
    for _ in range(100):''')
s=s.replace('    raw = complete.clone()', '''    # The DMA start pointers and per-channel gain registers are lost.
    # Banks are even and odd channel numbers in acquisition order.
    raw = complete.clone()
    delay = torch.randint(-2, 3, (2, N), generator=g)
    log_gain = torch.rand(19, N, generator=g) * .8 - .4
    for p in range(1, N):
        # Some registers survive from the previous second.
        hold = torch.rand(19, generator=g) < .42
        log_gain[hold, p] = log_gain[hold, p-1]
        same = torch.rand(2, generator=g) < .35
        delay[same, p] = delay[same, p-1]
    for bank in range(2):
        for p in range(N):
            raw[:, bank::2, p] = raw[:, bank::2, p].roll(int(delay[bank, p]), -1)
    raw *= log_gain.exp()[None, :, :, None]''')
s=s.replace('    packet = intact_backup + sigma', '''    # Block quantizer auto-ranging. Each feature has its own pedestal.
    scale = .7 + .65 * torch.rand(1, 1, N, 1, generator=g)
    offset = .38 * torch.randn(1, 1, N, 16, generator=g)
    packet = scale * intact_backup + offset + sigma''')
p.write_text(s)
