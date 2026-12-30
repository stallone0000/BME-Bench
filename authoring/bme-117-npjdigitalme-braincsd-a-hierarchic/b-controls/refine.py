import numpy as np
from torch import nn

class generator(nn.Module):
    def forward(self,individual,scan,series,context):
        if context is None:
            return individual,np.tile(scan['library'].mean(0),(6,1,1))
        B=scan['basis']
        cohort=[]
        for b in [B,*np.split(B,5)]:
            weight=b.var(axis=0)
            cohort.append(np.average(context,axis=0,weights=weight))
        cohort=np.array(cohort)
        return .94*individual+.06*cohort,cohort
