exec(open('distr.py').read().split('for j,z')[0])
P=np.array([9.04,2.10,20.,.01402,.00918,.760])
for name,a in [('mean',s.mean(2)),('med',np.median(s,axis=2)),('tr',top[:,:,1:-1].mean(axis=2))]:
 print(name)
 for i,j in [(0,2),(1,5),(3,3),(4,4),(0,3),(2,4),(3,5),(1,4),(2,3),(4,5),(0,5),(0,1)]:
    z=np.sqrt(.5*((a[:,:,i]/P[i])**2+(a[:,:,j]/P[j])**2))
    m=z.max(1)
    lim=m[:2].max()/.849
    print(i,j,round(lim,3),np.round(1-m[:2]/lim,3),np.where(z[2]>lim)[0])
 print('wall',a[2,:,3:5])
