from pathlib import Path
import ast
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('fixed six-row','fixed ten-row').replace('All five independent scans','All three independent scans').replace('Each of six hidden acquisition regimes contains five scans','Each of ten hidden acquisition regimes contains three scans').replace('RMS of the five scan errors','RMS of the three scan errors').replace('RMS of the six regime errors','RMS of the ten regime errors').replace('all 36 regime','all 60 regime').replace('840 seconds','570 seconds').replace('900-second','600-second')
s=s.replace('The subject target is','Frame t refers to t seconds from the first common-grid sample. Each native window j = 1,…,5 includes frames 40(j−1) through 40j−1, without padding or tapering. Event columns are sampled as supplied, with no periodic extension. The subject target is')
s=s.replace('The two interpolations are successive operations on sampled arrays.', 'At an exact integer use that sample alone, including either clamped endpoint. The two interpolations are successive operations on sampled arrays.')
s=s.replace('The preceding event vector','Ordered pairs have no rank or tie convention beyond which member receives weight a. The preceding event vector')
s=s.replace('The miniature call','Numeric inputs and outputs are evaluated in double precision. The miniature call')
s=s.replace('Pairing and drainage are independent of these labels.', 'Each library member is a weighted sum of a shared-factor Gram matrix (12 unit-row coordinates per parcel, weight 0.875), a same-network indicator matrix (weight 0.11) and the identity (weight 0.015). The factor coordinates are independent standard Gaussian before row normalization and fresh for each member. Pairing and drainage are independent of these labels.')
s=s.replace('The score is binary.', 'Every comparison uses the supplied ordering. There is no ranking or preference among tied valid estimates. The score is binary.')
p.write_text(s)
p=t/'instruction.md'
p.write_text(p.read_text().replace('The recruitment pattern can switch during a run.', 'Recruitment can switch during a run, changing which groups of parcels share most of their response variability.'))
rows=ast.literal_eval(ast.parse((t/'tests/phantom.py').read_text()).body[2].value)
s=(a/'r2-evidence/workload.md').read_text()
s=s[:s.index('| R01')] + ''.join('| R%02d | '%i+' | '.join(map(str,r))+' |\n' for i,r in enumerate(rows,1))+s[s.index('\n* Independently'):]
s=s.replace('five independent scans','three independent scans').replace('0.51 FF','0.875 FF').replace('0.38 I','0.015 I').replace('i = 5','i = 3').replace('remaining four','remaining two').replace('complete five sweeps','complete three sweeps')
(a/'r3/workload.md').write_text(s)
