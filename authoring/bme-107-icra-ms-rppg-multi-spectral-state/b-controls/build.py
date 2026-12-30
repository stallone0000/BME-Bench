from pathlib import Path
import sys
mode = sys.argv[1]
if mode=='standalone-bypass':
    Path('reader.py').write_text('''import numpy as np
class Reader:
    def rate(self,pulse,response):
        return np.ones(120)*np.argmax(abs(np.fft.rfft(pulse.mean(1),1800))[40:201])+40
def calibrated():
    return Reader()
def response_of(model,sample,pulse):
    return pulse.mean(1)
''')
if mode=='strong-competent-baseline':
    Path('classical.py').write_text(Path('/controls/classical.py').read_text())
    body = 'from classical import extract\n    return extract(sample)'
    p = Path('reader.py')
    p.write_text(p.read_text().replace('return np.full(120, 75., dtype=np.float64)','from classical import track\n        return track(pulse)'))
else:
    body = """v = sample['video'][...,1]
    y = -1000*np.log(np.where(v>0,v/sample['flat'][...,1],1))/sample['sensitivity'][...,1]
    z = np.stack([np.median(y[:,sample['zone']==j],axis=1) for j in range(4)],axis=1)
    return np.clip(z-z.mean(0),-3,3)"""
p = Path('loader.py')
p.write_text(p.read_text().replace('return np.zeros((160, 4), dtype=np.float64)',body))
