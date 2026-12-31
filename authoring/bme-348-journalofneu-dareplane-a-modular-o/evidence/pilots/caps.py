import re, pathlib,sys
task=pathlib.Path(sys.argv[1])
P=[3.18,.84,.804,.875,.272,.173]
R=[3.65,.96,1.02,1.0,.33,.235]
v=task/'tests/verify.py'
v.write_text(re.sub('limits = np.array.*\nworst = np.array.*',f'limits = np.array({P})\nworst = np.array({R})',v.read_text()))
c=task/'environment/CONTRACT.md'
c.write_text(c.read_text().split('| Exposure |')[0]+''.join(f'| {name} | {p} | {r} |\n' for name,p,r in zip(['Exposure','Early probability','Selection log','Waveform','Strength','Wrong selection'],P,R)))
