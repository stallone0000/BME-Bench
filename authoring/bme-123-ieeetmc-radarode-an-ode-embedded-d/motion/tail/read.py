from report import *
caps=limits('dev')
panel=['dev','stressa','stressb','stressc','mixed']
for n in panel:
 m=100*(1-means(n)/caps)
 print(n,round(m.min(),3),round(m.max(),3),m[-1].round(2),stats(n)[0])
x=np.stack([means(n) for n in panel[1:4]])
print((100*(1-x.mean(0)/caps)).round(2))
