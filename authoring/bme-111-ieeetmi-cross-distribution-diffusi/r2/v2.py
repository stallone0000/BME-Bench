from pathlib import Path
s=Path('v2/recover.py').read_text()
s=s.replace('    if stage == 3:\n        from sampler', '''    if stage == 2:
        self.previous = out.clip(0.,2.5)
    if stage == 3:
        from sampler''').replace('        for _ in range(4):','''        out = (out-.32*(x-self.previous)).clip(0.,2.5)
        for _ in range(3):''')
s=s.replace('[80,95,100,125] if follow else [175,235,235,275]', '[65,70,80,95] if follow else [155,190,205,220]').replace('.6*det.b + .4*dat', '.3*det.b + .7*dat')
Path('v2/recover.py').write_text(s)
