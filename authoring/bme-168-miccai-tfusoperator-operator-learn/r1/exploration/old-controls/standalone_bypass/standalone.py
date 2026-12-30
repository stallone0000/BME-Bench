"""Isolated homogeneous-medium field estimate."""
import numpy as np
def predict(case):
    grid=np.indices((12,)*3).reshape(3,-1).T-5.5
    phase=grid@case['axis'].T
    sector=case['ff'].reshape(3,16,-1).transpose(0,2,1)
    depth=case['ct'].sum((1,2,3))/144
    field=sector*np.exp((2j*np.pi*phase/1.5-.28*depth)*case['hz'][:,None,None]*1e-6)
    return abs(case['drive']@field.transpose(0,2,1)).reshape(3,-1,12,12,12)
if __name__=='__main__':
    from smoke import sample
    print('standalone output',predict(sample()).shape)
