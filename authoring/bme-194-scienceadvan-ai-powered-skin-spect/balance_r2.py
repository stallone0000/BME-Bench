from pathlib import Path
import json, statistics
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
pre=a/'prebalance'
p=t/'tests/grade.py'
s=(pre/'grade.py').read_text()
s=s.replace('FULL_TIMEOUT_SEC = 720.0','FULL_TIMEOUT_SEC = 960.0').replace('96 samples, 720s','96 samples, 960s')
s=s.replace('def generate_sample(regime_idx: int, seed: int)', 'def generate_sample(regime_idx: int, seed: int, block=None)')
s=s.replace('    filt = basis[:,2]-basis[:,3]+.24*np.sin(9*u+rng.uniform(0,6))','''    # Factorial coverage of programmed dose and filter alignment.
    # Independent random settings within each of the 4 x 6 strata.
    if block is None:
        block = int(rng.integers(PAIRS_PER_REGIME))
    power_bin, phase_bin = divmod(block,6)
    phase = phase_bin + rng.uniform()
    filt = basis[:,2]-basis[:,3]+.24*np.sin(9*u+phase)''')
s=s.replace('rng.uniform(.72,1.54)','(.72 + .205*(power_bin+rng.uniform()))')
s=s.replace('s = generate_sample(r_idx, seed)','s = generate_sample(r_idx, seed, p_idx)')
s=s.replace('        # 6. Reversed-order', '''        output_digest = hashlib.sha256()
        for name in sorted(loaded_outputs):
            for value in loaded_outputs[name]:
                output_digest.update(value.tobytes())
        runtime_summary["output_sha256"] = output_digest.hexdigest()

        # 6. Reversed-order''')
p.write_text(s)
p=t/'task.toml'
p.write_text((pre/p.name).read_text().replace('1000.0','1440.0'))
p=t/'environment/CONTRACT.md'
p.write_text((pre/p.name).read_text().replace('720 seconds','960 seconds').replace('1000 seconds','1440 seconds').replace('Regime membership is withheld.', 'Within each regime, programmed dose and return filter settings span a balanced range. Regime membership is withheld.'))
rows=[]
for name in ['pilot-dev','pilot-cal','prebalance/final-fresh']:
    r=json.loads((a/'logs/r2'/name/'results.json').read_text())['metrics']
    rows.append([r['pooled'],*r['regimes'].values()])
limits=[]
for i,group in enumerate(zip(*rows)):
    limits.append({m:round(statistics.mean(row[m] for row in group)/(.813 if i==0 else .802),6) for m in group[0]})
(a/'ceilings.json').write_text(json.dumps(limits,indent=2)+'\n')
