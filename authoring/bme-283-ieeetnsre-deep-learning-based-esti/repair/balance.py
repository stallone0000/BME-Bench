from pathlib import Path
import os
r=Path(os.environ['t'])
# Use bounded influence for phase bias, independent of the density of corrupt beacons.
p=r/'solution/repair.py'
s=Path('prebalance/repair.py').read_text().replace('''        bias = np.median(residual)
        spread = 1.48*np.median(abs(residual-bias))
        bio += np.clip(bias, -2, 2)*np.clip(spread-1, .05, .7)''','''        bias = 0.
        for _ in range(6):
            weights = 1/(1+((residual-bias)/1.7)**4)
            bias = (weights@residual)/(weights.sum()+2)
        bio += bias
        # Estimate jitter from short-term differences. Long episodes of
        # coherent bias must not increase the tolerance for outliers.
        jitter = np.median(abs(np.diff(y)))/.95''').replace('width = np.clip(.65*spread, 1.3, 3.0)','width = np.clip(1.7*jitter, 1.25, 3.0)')
p.write_text(s)
for folder,prior in [('balance','release'),('stress','replication')]:
    f=Path(folder)
    f.mkdir(exist_ok=True)
    for name in ['test.sh','sim_gait.py','verify_bme283.py']:
        z=Path('prebalance')/prior/name
        out=f/name
        out.write_text(z.read_text().replace('336 independent walks','344 independent walks').replace('regime == "R12_combined_adversarial" else 24','regime in ("R02_beacon_bias_bursts", "R12_combined_adversarial") else 20').replace('Oversample combined exposure','Oversample prolonged beacon bias with and without concurrent faults'))
        out.chmod(z.stat().st_mode)
