from pathlib import Path
import sys,re,hashlib
sys.path.insert(0,'fresh-final')
from batches import generate
for seed in [312071,791390209,490351727]:
    for i in range(12):
        raw=generate(i,seed)
        text=raw.decode().splitlines()
        b,q,l=map(int,text[0].split())
        assert 1<=b<=512 and 1<=q<=2400 and l in [4,5]
        assert len(text)==1+b+q
        refs=text[1:b+1]
        assert sum(map(len,refs))<=1500000
        for seq in refs:
            assert 5<=len(seq)<=24000 and max(map(len,seq.split('*')))>=5
            assert re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]+(?:[*][ACDEFGHIKLMNPQRSTVWY]+)*',seq)
        for line in text[1+b:]:
            d,x=line.split()
            assert 75<=int(d)<=100 and re.fullmatch('[ACDEFGHIKLMNPQRSTVWY]{5,32}',x)
        print(seed,i,sum(map(len,refs)),max(map(len,refs)),hashlib.sha256(raw).hexdigest())
