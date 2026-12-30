"""Tiny shape and API check only."""
import tempfile
from pathlib import Path
import numpy as np
from pipeline import analyze

with tempfile.TemporaryDirectory() as directory:
    tmp = Path(directory)
    n = 36
    with open(tmp/'meta.csv','w') as meta:
        print('File.Name,slide,niche,x,y,tumor,immune,stroma',file=meta)
        for k in range(n):
            print(f'S{k},{k//18},{k%3},{100+300*(k%6)},{100+300*(k//6)},'
                  f'{30+k%5},{40-k%7},{30+k%7-k%5}',file=meta)
    rng = np.random.default_rng(1)
    with open(tmp/'pg.tsv','w') as pg:
        print('Protein.Group','Protein.Names','Genes','RT',*[f'S{k}' for k in range(n)],sep='\t',file=pg)
        for i in range(60):
            row = list(18+rng.normal(size=n))
            row[i%n] = ''
            print(f'P{i}',f'W{i%10}',f'G{i}',rng.random(),*row,sep='\t',file=pg)
    offset, estimated = analyze(tmp/'pg.tsv',tmp/'meta.csv')
    assert offset.shape == estimated.shape == (n,60)
    print('API OK')
