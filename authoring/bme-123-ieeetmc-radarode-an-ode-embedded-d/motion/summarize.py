from report import *
import ast
caps=np.array(list(ast.literal_eval((task/'tests/check.py').read_text().split('limits = ')[1].split('axes=')[0]).values()))
for n in ['serial/dev','serial/fresh','pilot1846037','pilot7209381','calibration2/fresh','mixed','dev','stressa','stressb','stressc','dev2','stressa2','stressb2','stressc2']:
 try:
    m=100*(1-rows(n)/caps)
    print(n,round(m.min(),3),round(m.max(),3),m[-1].round(2),stats(n)[0])
 except (FileNotFoundError,ValueError,IndexError,StopIteration,KeyError): pass
