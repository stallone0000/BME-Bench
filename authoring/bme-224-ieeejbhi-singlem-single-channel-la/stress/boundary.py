"""Private high-amplitude packet regression, independent of the blind cases."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.fft import dct, idct
import torch
from adapter import Adapter
from signals import suite

torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
adapter = Adapter()
# Include opposite-polarity exact-limit peaks and safe rows in the same call.
rows = suite(734811568)
rows[:96] *= (100 / np.max(np.abs(rows[:96].astype(float)), axis=1))[:,None]
rows[96:144] = -rows[:48]
assert np.all(np.abs(rows).max(axis=1)[:144] == 100)
assert (np.sort(dct(rows.astype(float), norm="ortho")**2,axis=1)[:,:300].sum(1)>0).all()
x = torch.tensor(rows, device='cuda')
q = adapter.pack(x)
assert q.dtype == torch.int16 and q.is_cuda and q.shape == x.shape
assert np.array_equal(x.cpu().numpy(),rows)
q = q.cpu().numpy()
# For a paired comparison run the pre-guard quantizer with identical fitted values.
prefix, marker, rest = Path('adapter.py').read_text().partition('        # Check the actual wire values')
assert marker
ns = {}
exec(prefix + '        return codes\n',ns)
orig = ns['Adapter']().pack(x).cpu().numpy()
def peaks(packet):
    return np.abs(idct(packet.astype(float)/128, type=2, norm='ortho')).max(axis=1)
raw_peak, final_peak = peaks(orig), peaks(q)
over = raw_peak > 100
assert over.any() and (~over).any()
assert np.array_equal(orig[~over], q[~over])
assert np.all(final_peak <= 100)
assert not np.any((orig==0) & (q!=0)) and np.all(np.count_nonzero(q,axis=1)<=164)
assert np.all(np.abs(q.astype(int)) <= np.abs(orig.astype(int)))
print(json.dumps(dict(rows=len(q), repaired=int(over.sum()), untouched=int((~over).sum()),
                      max_before=float(raw_peak.max()), max_after=float(final_peak.max()),
                      max_repaired=float(final_peak[over].max()), peak_slots=int(np.count_nonzero(q,axis=1).max()),
                      sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                      gpu_mib=torch.cuda.max_memory_reserved()/2**20)))
