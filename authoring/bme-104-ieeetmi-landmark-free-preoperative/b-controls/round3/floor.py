from metrics import *
import views
from pathlib import Path
s=Path('views.py').read_text().replace('exposures=','exposures=').replace('yield dict(fixed','yield X-.055*np.sin(6*q+phi-2.1-.55*l-.60*w-.35*np.tanh(yy[:3])),dict(fixed')
exec(s[s.index('def sequence'):],vars(views))
a=[]
for i in range(20):
 for X,f,t in views.sequence(i):
  E=edges(f['F'])
  a.append(100*rms((length(X,E)-length(t[0],E))/length(f['V'],E)))
print([float(np.max(np.mean(np.reshape(a,(-1,n)),1))) for n in (120,12,6)])
