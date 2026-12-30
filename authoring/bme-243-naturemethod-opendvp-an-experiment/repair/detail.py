import numpy as np
from grade import generate_assay,write_assay_files,build_moran_weights,compute_moran
from pipeline import analyze
import warnings
warnings.filterwarnings("ignore")
import coverage_qc as qc, recovery
for r,rep,off in [(2,0,2261027974),(3,0,2260027971)]:
 t,data=generate_assay(r,rep,off)
 write_assay_files(data,"pg","meta")
 A,X=analyze("pg","meta")
 ad=qc.filter_features_byNaNs(__import__('pipeline').DIANN_to_adata('pg',metadata_path='meta'),grouping='niche')
 ad.X-=A
 p=recovery.decompose(ad,ad.X,20)
 g,f,u=qc.fields(ad,p-p.mean(0),np.empty((ad.n_vars,0)))
 u/=u.std(0)
 err=((X-t.X_true)**2*t.missing_mask).sum(0)
 for j in np.argsort(-err)[:7]:
  y=t.X_true[:,j]
  D=np.c_[g,f,u]
  b=np.linalg.pinv(D)@y
  print(j,int(err[j]),'n',g.T@np.isfinite(ad.X[:,j]),'rmse',round(np.std(y-D@b),2),'beta',b.round(2))
  print('true/pred',np.round(g.T@y/36,1),np.round(g.T@X[:,j]/36,1))
