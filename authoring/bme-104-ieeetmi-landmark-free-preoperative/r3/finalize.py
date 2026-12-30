from pathlib import Path
import sys
level=sys.argv[1]
p=Path('tests/views.py')
s=p.read_text().replace('.30*','.'+level+'*')
s=s.replace('SEED = 385021','SEED = 385021\nPATIENTS = 2\nEPOCHS = 6\n').replace('g=j//2','g=j//PATIENTS').replace('for e in range(6):','for e in range(EPOCHS):')
p.write_text(s)
p=Path('tests/grade.py')
s=p.read_text().replace('from views import *','''import numpy as np
from views import (PATIENTS, names, sequence, barriers, centered, edges, render,
                   interp, length)

count = PATIENTS * len(names)
total = count + len(names) + 1''')
s=s.replace('range(20)','range(count)').replace('j//2','j//PATIENTS').replace('j%2','j%PATIENTS').replace('2*i:2*i+2','PATIENTS*i:PATIENTS*(i+1)').replace('range(2)','range(PATIENTS)').replace('total\':31','total\':total').replace('31-passed','total-passed').replace('passed==31','passed==total').replace('np.frombuffer(worker.stdout.read(1630*8),dtype=\'<f8\')','np.frombuffer(worker.stdout.read(1630*8),dtype=\'<f8\').copy()')
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('0.30 sin','0.'+level+' sin').replace('0.30 cos','0.'+level+' cos')
s=s.replace('The fixed pose operator returns','The fixed implementation determines the rotation in case of nonunique minimizers. The fixed pose operator returns')
s=s.replace('No consistent winding is promised','Faces are two-sided. No consistent winding is promised')
s=s.replace('At epochs 3–5 every','At epochs 3–5 every')
s=s.replace('These bounds apply before measurement noise.', 'Center U by the arithmetic mean of its m rows. These bounds apply before measurement noise.')
s=s.replace('only at epochs 0–2 the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j, ','')
s=s.replace('Sensor field k is','At epochs 0–2 D also includes the six unit-amplitude sine and cosine fields of 6 materialᵢⱼ along the corresponding axis j. Sensor field k is')
p.write_text(s)
