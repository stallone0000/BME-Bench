from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'tests/verifier_core.py'
s=Path('r1/original/task/tests/verifier_core.py').read_text()
pre,sites=s.split('SITES: tuple[SiteConfig, ...] = (')
sites,post=sites.split('\n)\n\n\ndef _generate_subject_anatomy')
blocks=sites.split('\n    SiteConfig(')
s=pre+'''COHORTS = 6
SUITE = 286101

SITES: tuple[SiteConfig, ...] = ('''+''.join('\n    SiteConfig('+blocks[i] for i in (5,7,8,12))+'''
)

# Log-sensitivity noise by module row and column, probability of a
# transient partial loss in any one electronics block.
ELECTRONICS = {
    'motion': (.23, .12, .022),
    'response': (.11, .23, .030),
    'clearance': (.17, .17, .045),
    'compound': (.19, .19, .032),
}


def sensitivity(rng, cfg, protocol):
    sr, sc, dropout = ELECTRONICS[cfg.name]
    # Different operating point even on a repeat of the same patient.
    scale = rng.uniform(.7, 1.25) * (1 if protocol == "dep" else .62)

    def strip(size, sd):
        z = rng.normal(0, scale * sd, size)
        z[rng.integers(size)] -= rng.uniform(0, .45) * scale
        z = z.clip(-.65, .48)
        return np.exp(z - z.mean())

    gain = np.outer(strip(14, sr), strip(10, sc))
    cold = rng.random(gain.shape) < dropout * scale
    gain[cold] *= rng.uniform(.22, .58, cold.sum())
    return gain.repeat(4, axis=0).repeat(4, axis=1)


def _generate_subject_anatomy'''+post
for old,new in zip(['site_05_strong_respiration','site_07_nonlinear_calibration','site_08_renal_physiology','site_12_multistress'],['motion','response','clearance','compound']):
 s=s.replace(old,new)
s=s.replace('12 diverse clinical/physical','four clinical/physical').replace('2 cohorts per site','six cohorts per site')
s=s.replace('    lam = np.maximum(0.0, exposure * (blurred + floor))','''    # High true/random coincidence rates with spatially unstable sensitivity.
    exposure *= 2.1 if protocol == "ref" else 2.5
    floor *= 4 if protocol == "ref" else 3
    lam = exposure * sensitivity(rng, cfg, protocol) * (blurred + floor)''')
s=s.replace('cfg.seed * 100 + cohort_idx * 17 + 7','[SUITE, cfg.seed, cohort_idx]').replace('SITES[6]', 'SITES[3]').replace('for coh in range(2):','for coh in range(COHORTS):').replace('mean of its 2 cohort values','mean of all cohort values').replace('0.5 * (cohort_results[0][m] + cohort_results[1][m])','np.mean([c[m] for c in cohort_results])')
s=s.replace('560.0 - elapsed','600.0 - elapsed').replace('max(10.0, 600.0 - elapsed)','max(0.01, 600.0 - elapsed)')
s=s.replace('    peak_mib = float(max(rss_self_kb, rss_child_kb) / 1024.0)','    peak_mib = float((rss_self_kb + rss_child_kb) / 1024.0)').replace('3072','2048')
s=s.replace('site_joint: dict[str, float] = {}','site_joint: dict[str, float] = {}')
p.write_text(s)
