import numpy as np
for i,paths in enumerate([("fsaverage_volume","fsaverage_volume_val"),("OAS004/HeadInformationtrain-fwd","OAS004/HeadInformationval-fwd")]):
    fields=[]
    for path in paths:
        d=np.load('/src/'+path+'.npy',allow_pickle=True)[()]
        idx=np.array(np.unravel_index(d['source_inds'],(29,)*3,order='F')).T
        mask=(idx%2==0).all(axis=1)
        xyz=d['grid_loc'][mask]*1000
        ijk=idx[mask]//2
        assert np.allclose(np.linalg.norm(xyz-xyz[0],axis=1),14*np.linalg.norm(ijk-ijk[0],axis=1),atol=.002)
        fields.append(d['LeadField'].reshape(61,-1,3)[:,mask])
    print(xyz.shape,ijk.max(0),ijk.min(0),np.corrcoef(np.ravel(fields[0]),np.ravel(fields[1])))
    np.savez('/out/head%d.npz'%i,fields=np.array(fields,dtype='f'),xyz=xyz,ijk=ijk)
