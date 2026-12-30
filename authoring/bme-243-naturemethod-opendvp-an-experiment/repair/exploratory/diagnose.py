import numpy as np
from grade import generate_assay,write_assay_files,build_moran_weights,compute_moran
from pipeline import analyze
import warnings
warnings.filterwarnings("ignore")
arr=[]
for k in [0,1,2,4,5,7,8,9,10,11]:
 t,data=generate_assay(k,0)
 write_assay_files(data,"pg","meta")
 A,X=analyze("pg","meta")
 w=build_moran_weights(t.slide,t.x,t.y)
 for s in [0,1]:
  rows=t.slide==s
  arr.append(np.array([t.X_true[rows].std(0),compute_moran(t.X_true,*w)[s],compute_moran(X,*w)[s],X[rows].std(0),np.sqrt(((X-t.X_true)[rows]**2).mean(0))]).T)
a=np.vstack(arr)
for lo,hi in zip([0.,.08,.10,.12,.15,.20,.3,.5],[.08,.10,.12,.15,.20,.3,.5,4.]):
 b=a[(a[:,0]>lo)&(a[:,0]<=hi)]
 print(lo,len(b),b.mean(0).round(4),np.sqrt(((b[:,1]-b[:,2])**2).mean()), np.percentile(b[:,2],[5,25,50,75,95]).round(3))
