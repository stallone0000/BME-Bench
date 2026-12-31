import sys, subprocess
import numpy as np
if sys.argv[1]=='transfer':
    with open('out/blocks','wb') as f:
        subprocess.run(['out/transfer',sys.argv[2]],stdout=f,check=True)
else:
    from estimate import recover
    for i in range(int(sys.argv[2])):
        with np.load(f'{i}.npz',allow_pickle=False) as f:
            case={k:v.item() if v.ndim==0 else v for k,v in f.items()}
        q=recover(**case)
        if not isinstance(q,np.ndarray) or q.dtype!=np.float64 or q.shape!=case['frames'].shape[1:]:
            raise ValueError('shape or dtype')
        if not (np.isfinite(q).all() and q.min()>=0 and q.max()<=.8): raise ValueError("dose range")
        q.tofile(f'out/{i}.bin')
