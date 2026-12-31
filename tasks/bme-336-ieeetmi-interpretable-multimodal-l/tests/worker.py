"""Only public acquisition arrays cross this interface."""
import sys
from pathlib import Path
import numpy as np

def main():
    sys.path.insert(0,'/workspace')
    from preprocess_reg import process
    path=Path(sys.argv[1])
    for command in sys.stdin:
        if command.strip()!='go':
            break
        with np.load(path/'input.npz',allow_pickle=False) as inp:
            pose,delta=process(dict(inp))
        with (path/'answer.bin').open('wb') as f:
            for value,shape in [(pose,(2,2,10,4)),(delta,(2,10,48,48))]:
                assert isinstance(value,np.ndarray) and value.dtype.kind=='f' and value.shape==shape
                f.write(value.astype('<f8').tobytes())
        print('complete',flush=True)

if __name__=='__main__':
    main()
