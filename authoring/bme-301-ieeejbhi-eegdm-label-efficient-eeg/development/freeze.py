from pathlib import Path
import sys
e=Path(sys.argv[1])
c=e/'CONTRACT.md'
s=c.read_text().replace('SUBJECTS','8').replace('W selects entire low-amplitude epochs in the phantom\'s weak stratum, defined below.', 'W selects complete weak epochs, defined below.')
s=s[:s.index('The weak stratum')]+'''An epoch is weak exactly when the maximum absolute Y over both sources and all its samples is greater than zero and at most 52 µV. Both sides are included, even if only one is active. '''+s[s.index('All denominators'):]
s=s.replace('THRESHOLDS','''| Lost deflection | N(K−Y) / N(Y) | 0.304 | 0.360 |
| Extraneous voltage | N(P−K) / N(Y) | 0.196 | 0.270 |
| Slope | N(D(P−Y)) / N(DY) | 0.393 | 0.488 |
| Slow component | N(S(P−Y)) / N(SY) | 0.383 | 0.448 |
| Weak activity | N((P−Y)[W]) / N(Y[W]) | 0.516 | 0.675 |''')
c.write_text(s)
p=Path('evaluate.py')
p.write_text(p.read_text().replace('.36,.277,.476,.447,.656','.36,.270,.488,.448,.675'))
