from pathlib import Path
s=Path('original.py').read_text()
s=s.replace('stiffness*freq*(freq**3+.003*freq+.0002)','stiffness*(freq**6*2500 + .2*freq**3 + .0001*freq)').replace('1.25,17','1.25,12').replace('.60,13','.60,10').replace('.15,20','.15,15').replace('range(4)','range(3)')
Path('high.py').write_text(s)
