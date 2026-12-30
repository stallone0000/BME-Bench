from pathlib import Path
from collections import Counter
import hashlib
import importlib.util
import sys
sys.path.insert(0,'/workspace')
import model
tok=model.KmersTokenizer()
def source(p):
    spec=importlib.util.spec_from_file_location("gen",p+"/regimes.py")
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    panels=mod.build_regime_specs(tok)
    streams = [stream for _,group in panels for stream in group]
    return mod.OFFSET,streams
runs=[source(p) for p in ('/tests','/calibration','/validation')]
dnas=set()
masks=set()
weights=None
for offset,streams in runs:
    assert len(streams)==24
    assert len({s[0]['seed'] for s in streams})==24
    configs=[s[0]['seed'] for s in streams]
    if weights: assert weights==configs
    weights=configs
    words={s[0]['dna'] for s in streams}
    patterns={str(p['masks']) for s in streams for p in s}
    assert not (words&dnas or masks&patterns)
    assert len(words)==24 and len(patterns)==96
    dnas.update(words)
    masks.update(patterns)
    sizes=[len(tok.tokenize(t)[1]) for t in words]
    print('offset',offset,'tokens',min(sizes),max(sizes),hashlib.sha256(repr(streams).encode()).hexdigest())
print('72 distinct loci and 288 distinct mask triples, same 24 frozen encoders')
