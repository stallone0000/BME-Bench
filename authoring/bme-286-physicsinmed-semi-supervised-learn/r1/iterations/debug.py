import sys
sys.path[:0] = ['/workspace','/tests']
import verifier_core as v
import numpy as np
from data_load import Dose_Data
import torch,training
from model_load import Encoder
for cfg in v.SITES:
 c=v.generate_cohort(cfg,0)
 b=c['batch']
 x=np.concatenate([Dose_Data(**{k:a[j:j+100] for k,a in b.items()}).recover() for j in range(0,400,100)])
 i=c['idx_test']
 print(cfg.name,'min,median,max')
 print(np.percentile(x,[0,50,100],axis=0).round(2))
 dd=np.abs(np.diff(np.log(x[i]),axis=1))
 print('repeat',np.mean(dd,axis=0).round(3), 'big',(dd>.5).sum(axis=0))
