from pathlib import Path
old = Path('../../easy-pool')/(Path.cwd().name+'__round-0')/'tests'
s=(old/'verifier_workloads.py').read_text()
s=s[:s.index('# Three separate')]+'''START_SEED = 163117
N_FIELDS = 24


'''+s[s.index('def _sample_nb'):]
s=s[:s.index('def get_12')]+'''def regimes():
    # Independent changes in readout reliability, biology and chemistry.
    specs = [
        ("R1_index_dropout", "F4_registration", .908,.913,.085,.75,.18,.13, .08, "mix", .32, [48,108], .52, 2.5),
        ("R2_fast_reversals", "F4_registration", .923,.908,.092,.82,.32,.23, .16, "active_mimic", .31, [58,124], .47, 4.),
        ("R3_lot_contrast", "F5_chemistry", .91,.913,.105,1.02,.38,.12, .14, "lineage_mimic", .33, [50,116], .62, 1.2),
        ("R4_partial_panel", "F5_chemistry", .92,.925,.084,.69,.35,.18, .11, "mix", .43, [52,140], .58, 3.),
        ("R5_short_islands", "F6_tissue", .866,.873,.072,.78,.42,.11, .10, "active_mimic", .28, [54,130], .48, 2.),
        ("R6_depth_skew", "F6_tissue", .914,.919,.115,.89,.31,.14, .12, "state_mimic", .31, [28,86,162], .52, 1.8),
    ]
    for name, family, sl, sr, jump, lot, tags, h0, h1, mode, mask, depths, sd, spike in specs:
        cfg = dict(B=64, L=32, stay_l=sl, stay_r=sr, jump_f=jump, f_lo=.035,
                   f_hi=.64, f_jitter=.036, f_drift=.008, depths=depths,
                   eff_sd=sd, exposure=spike, mask_frac=mask, amb_mode=mode,
                   contrast=lot, read_rate=tags, switches=(h0,h1))
        if name.startswith('R5'):
            cfg.update(asym_l=True, pi_r=[.60,.23,.17])
        if name.startswith('R6'):
            cfg.update(pi_l=[.4,.22,.18,.12,.08], asym_r=True, stay_r_act=.845)
        yield name, family, cfg


def readout(B, L, cfg, gen):
    # Each cartridge runs two lanes. The split libraries may lose registration
    # independently. There is only one source for each observed molecule.
    C = B // 2
    pairs = torch.randperm(B*L, generator=gen).reshape(C, L, 2)
    band = torch.randperm(96, generator=gen) % 2
    lots = torch.randperm(C, generator=gen) % 3
    signatures = torch.randn(3, 96, dtype=torch.double, generator=gen)
    signatures -= signatures.mean(1, keepdim=True)
    signatures -= signatures.mean(0, keepdim=True)
    effect = torch.empty(B*L, 96, dtype=torch.double)
    effect[pairs] = (cfg.get("contrast", .72)*signatures[lots]).exp()[:, None, None]
    swaps = []
    for h in cfg.get("switches", (.12, .09)):
        flips = torch.rand(C, L, generator=gen) < h
        flips[:,0] = torch.rand(C, generator=gen) < .5
        swaps.append(flips.long().cumsum(1)%2)
    swaps = torch.stack(swaps, 2)
    right = torch.arange(2) == swaps.unsqueeze(-1)
    tags = torch.poisson(cfg.get("read_rate", .35) * torch.where(right, .84, .16), generator=gen).long()
    return pairs, band, effect, swaps, tags


'''+s[s.index('def generate_field'):]
s=s.replace('idx = torch.randint(0, len(depths_list), (N,), generator=gen)', '''pairs, band, effect, swaps, tags = readout(B, L, cfg, gen)
        idx = torch.empty(N, dtype=torch.long)
        idx[pairs] = torch.randint(0, len(depths_list), (*pairs.shape[:2], 1), generator=gen)''')
s=s.replace('mu = depth.unsqueeze(1)', 'mu = effect * depth.unsqueeze(1)').replace('        if "n_unmeas"', '''        for b in (0, 1):
            left, right = pairs[swaps[..., b].bool()].unbind(1)
            cols = torch.where(band == b)[0]
            a, z = left[:, None], right[:, None]
            counts[a, cols], counts[z, cols] = counts[z, cols], counts[a, cols]
        split = torch.zeros(N, dtype=torch.bool)
        split[pairs[swaps[..., 0] != swaps[..., 1]]] = True

        if "n_unmeas"''')
s=s.replace('paths=paths,','paths=paths, pairs=pairs, band=band, tags=tags,').replace('truth = dict(l=', 'truth = dict(split=split, l=').replace('has_act and has_rst', 'split.any() and has_act and has_rst').replace('float(J.mean()', 'float(J[truth["split"]].mean()')
Path('tests/verifier_workloads.py').write_text(s)
s=(old/'run_verifier.py').read_text()
s=s[:s.index('def _clone_assay')]+'''def _clone_assay(assay):
    return {k: v.clone() if torch.is_tensor(v) else v for k, v in assay.items()}


def _assay_equal(a, b):
    return a.keys() == b.keys() and all(
        torch.equal(a[k], v) if torch.is_tensor(v) else a[k] == v for k, v in b.items()
    )


def _permute_genes(genes, assay, perm):
    clone = _clone_assay(assay)
    for key in ('counts', 'band', 'ambient', 'spike'):
        clone[key] = clone[key][..., perm]
    return genes[perm].clone(), clone


'''+s[s.index('class VerifierResult'):]
s=s.replace('get_12_regimes()', 'regimes()').replace('12 Private Scoring Regimes (9 fields each = 108 fields)','Private scoring regimes').replace('Independent blind hidden verifier', 'Split-panel verifier')
s=s[:s.index('        for p_idx')]+'''        for rep in range(vw.N_FIELDS):
            pseed = vw.START_SEED + 1000 * r_idx + rep
            bseed = vw.START_SEED + 100000 + 1000 * r_idx + rep
'''+''.join(line[4:] for line in s[s.index('                genes, assay, truth = vw'):s.index('            if err_msg is not None:')].splitlines(keepends=True))+s[s.index('        dt_r = '):]
s=s.replace('    panel_cache = {}','    panel_cache = None').replace('round(means[k], 6)','means[k]').replace('round(pooled, 6)','pooled')
Path('tests/run_verifier.py').write_text(s)
