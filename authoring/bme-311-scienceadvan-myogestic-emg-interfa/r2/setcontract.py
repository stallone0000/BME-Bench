from pathlib import Path
import os
p=Path(os.environ['t'])/'environment/CONTRACT.md'
s=Path('frozen-contract.md').read_text().replace('before live signal processing.', '''before live signal processing. In particular, the notch cascade is
initialized again on the first live sample. Packet boundaries introduce
no extra padding. The first four packets in each stream form tick zero.''').replace('It is synchronized with the\nactivation envelope of its 72 samples.', '''It is synchronized with the
activation envelope of its 72 samples. Row t of targets labels calibration
record t. The first live decision uses only live tick zero and calibration.''').replace('can be fractional, static, or vary smoothly by up to 0.5 row per tick.', '''can be fractional, static, or vary smoothly by up to 0.5 row per tick.
  The initial live placement may be anywhere in this range. The rate
  bound applies between consecutive live ticks, including rest.''').replace('the sum of those weights. There is no initial zero in this average.', '''the sum of those weights. There is no initial zero in this average.
Thus p at tick zero equals the first live drive. Calibration commands
never enter the servo.''')
s=s.replace('0.0404 | 0.065','0.0404 | 0.067').replace('0.0256 | 0.0395','0.0244 | 0.0306').replace('0.060 | 0.068','0.0575 | 0.072').replace('0.072 | 0.0845','0.0675 | 0.079').replace('0.01745 | 0.0245','0.0172 | 0.0225').replace('0.0212. Count','0.0205. Count')
p.write_text(s)
