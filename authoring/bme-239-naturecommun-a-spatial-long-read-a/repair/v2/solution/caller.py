from anchors import BarcodeDetector
import ctypes as ct
from pathlib import Path
from math import log

lib=ct.CDLL(str(Path(__file__).with_name('infer.so')))
Array=ct.c_double
def profile(raw,b):
    s,q,a=raw
    p=ct.create_string_buffer(lib.size_bytes())
    l,r=divmod(lib.evidence(s,q,a,b.encode(),p),100)
    return s[l:r],q[l:r]

class Caller(BarcodeDetector):
    def __init__(self, whitelist):
        super().__init__(whitelist)
        self.tags=whitelist
        self.panel=''.join(whitelist).encode()

    def _find_barcode_umi_fwd(self, read_id, seq, q, span, start, end, polyt, hits):
        raw=(seq.encode(),bytes(q),start)
        n=len(self.tags)
        data=(Array*n)()
        top=lib.scan(*raw,self.panel,n,data)
        cutoff=data[top]*1e-6
        den=sum(data) or 1
        weights={self.tags[j]:log(max(1.e-40,v/den)) for j,v in enumerate(data) if v>=cutoff}
        obs,quality=profile(raw,self.tags[top])
        return weights,obs,raw,quality
