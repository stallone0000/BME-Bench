from pathlib import Path
import os
task=Path(os.environ['T'])
rows=[
('Pooled','0.02582 0.04302 0.00666 0.00001195'),
('Ordinary except bank loss','0.0278 0.045 0.0083 0.0000154'),
('Bank loss session','0.037 0.071 0.009 0.0000188'),
('High-pickup session','0.0255 0.045 0.0087 0.000014'),
('Combined session','0.042 0.075 0.0087 0.0000178')]
p=task/'environment/CONTRACT.md'
s=p.read_text()
p.write_text(s[:s.index('| Pooled |')]+'\n'.join('| '+name+' | '+' | '.join(row.split())+' |' for name,row in rows)+s[s.index('\n\nReward is'):])
p=task/'tests/phantom.py'
s=p.read_text()
pool,ordinary,bank,pickup,combined=['['+', '.join(row.split())+']' for _,row in rows]
p.write_text(s[:s.index('ordinary =')]+f'''ordinary = {ordinary}
bank = {bank}
pickup = {pickup}
combined = {combined}
pooled = {pool}
limits = np.array([ordinary]*4 + [bank] + [ordinary]*3 + [pickup]*3 + [combined, pooled])
'''+s[s.index('grid='):])
