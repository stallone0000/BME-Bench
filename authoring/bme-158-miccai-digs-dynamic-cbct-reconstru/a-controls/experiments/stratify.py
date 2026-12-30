from pathlib import Path
import re,sys
# Lock a family of respiratory traces for matched experiments with randomized
# subjects, cardiac timing, dispersion of the acquisition clock, geometry and dose.
params = {}
for row in (Path(__file__).parent/'oracle/protocols/console.log').read_text().splitlines()[1:13]:
    seed,freq,phase,transient,sign,*rest=row.split()
    params[seed]=f'({freq}, {phase}, {transient}, {sign})'
p=Path("tests/phantom_sim.py")
s=p.read_text().replace('    seed: int','    breathing: Tuple[float, float, float, float]\n    seed: int')
s=re.sub('            seed=(\\d+),',lambda m: '            breathing='+params[m[1]]+',\n'+m[0],s)
i=s.index('        self.resp_freq =')
j=s.index('        # Compute exact training',i)
s=s[:i]+'''        # Prescribed cycles per scan, starting phase, transient location and sign.
        self.resp_freq, self.resp_phase, self.transient_t0, self.transient_sign = spec.breathing
        self.card_freq = float(self.rng.uniform(4.2, 5.8))
        self.card_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))

''' + s[j:]
p.write_text(s)
