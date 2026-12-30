from report import *
caps=limits("dev")
for n in ['dev','stressa','stressb','stressc','dev2','stressa2','stressb2','stressc2','../mixed','../pilot1846037','../pilot7209381','../serial/fresh','../calibration2/fresh','../stressa','../stressb','../stressc']:
 try:
    m=100*(1-rows(n)/caps)
    print(n,round(m.min(),3),round(m.max(),3),m[-1].round(2),stats(n)[0])
 except (FileNotFoundError,ValueError,IndexError,StopIteration,KeyError): pass
x=np.stack([means(n) for n in ['stressa','stressb','stressc']])
print((100*(1-x.mean(0)/caps)).round(2))
