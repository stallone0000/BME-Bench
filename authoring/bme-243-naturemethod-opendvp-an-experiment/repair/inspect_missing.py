import numpy as np
from grade import generate_assay,write_assay_files,build_moran_weights,compute_moran
from pipeline import analyze
import warnings
warnings.filterwarnings("ignore")
import coverage_qc as qc, recovery
for r,rep,off in [(7,2,2258027965),(3,0,2260027971),(2,1,2258027965)]:
 t,data=generate_assay(r,rep,off)
 write_assay_files(data,"pg","meta")
 A,X=analyze("pg","meta")
 ad=qc.filter_features_byNaNs(qc_ad:=__import__('pipeline').DIANN_to_adata('pg',metadata_path='meta'),grouping='niche')
 ad.X-=A
 pred=recovery.decompose(ad,ad.X,20)
 print(r,rep,off)
 for mask in [t.interf_mask,t.missing_mask]:
  err=(X-t.X_true)[mask]
  print(np.sqrt((err**2).mean()).round(4),np.percentile(abs(err),[90,99,99.9,100]).round(3), 'extreme SSE',np.sum(err[abs(err)>.6]**2)/np.sum(err**2))
  I,J=np.unravel_index(np.argsort(-np.where(mask,abs(X-t.X_true),0.),axis=None)[:4],X.shape)
  print(np.array([J,ad.X[I,J],pred[I,J],X[I,J],t.X_true[I,J]]).round(2).T)
 j=J[0]
 for sl in range(2):
  for k in range(3):
   m=(t.slide==sl)&(t.niche==k)
   print((sl,k),np.isfinite(ad.X[m,j]).sum(),np.round([np.nanmedian(ad.X[m,j]),pred[m,j].mean(),X[m,j].mean(),t.X_true[m,j].mean(),t.A_true[m,j].mean()],3))
