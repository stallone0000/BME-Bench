"""Record the physiological drive of each programmed phantom experiment."""
from pathlib import Path
import re
p=Path('../../../tasks/bme-158-miccai-digs-dynamic-cbct-reconstru/tests/phantom_sim.py')
s=p.read_text()
for l in Path('oracle/clocks/console.log').read_text().splitlines():
    seed,freq,phase=l.split()
    s=s.replace(f'            seed={seed},',f'            cardiac=({freq}, {phase}),\n            seed={seed},')
s=s.replace('    breathing: Tuple', '    cardiac: Tuple[float, float]\n    breathing: Tuple')
s=s.replace('        self.card_freq = float(self.rng.uniform(4.2, 5.8))\n        self.card_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))', '        self.card_freq, self.card_phase = spec.cardiac')
p.write_text(s)
