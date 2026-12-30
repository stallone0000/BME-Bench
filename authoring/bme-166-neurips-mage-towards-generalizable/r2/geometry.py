from workload import *
from instrument import Instrument
import hashlib
ref=Instrument(800)
for reg in [PREFIX_SPEC,*REGIMES]:
    lens=[]
    bad=[]
    unique=set()
    sd=[]
    for ep in generate_recording(ref,reg,2 if reg is PREFIX_SPEC else 12):
        for lead,row in enumerate(ep['mask'][0]):
            starts,ends=np.flatnonzero(np.diff(np.r_[False,row,False])).reshape(-1,2).T
            length=ends-starts
            lens.extend(length)
            if np.any((length<3)|(length>np.where(starts//50!=(ends-1)//50,10,8))):bad.append((ep['epoch'],lead,length.max()))
            assert not any(np.array_equal(row[:800-p],row[p:]) for p in range(1,401) if not 800%p)
        assert np.all(ep['mask'].reshape(-1,50).sum(1)==20)
        for idx,sig,hp in zip(ep['indices'],ep['sigma'],HP_WORDS):
            assert idx.tobytes() not in unique
            unique.add(idx.tobytes())
            sd.extend(sig[:hp:4]*1e6)
    assert not bad
    print(reg.name,len(unique),np.mean(sd),np.bincount(lens),bad)
