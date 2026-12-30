"""Measure the dense effect of dropping arterial history at delayed read."""
import torch
from clinical_phantoms import build_all_scans
from reference_ops import enhancement,ref_response_fast

for study in build_all_scans():
    raw=study['x'].reshape(4,-1,8)
    q=study['questions']
    prior=q.new_full((len(q),raw.size(1)),1/raw.size(1))
    full=enhancement(raw)[3]
    late=enhancement(raw[[0,0,2,3]])[3]
    y=ref_response_fast(full[None],q,prior)[1]
    z=ref_response_fast(late[None],q,prior)[1]
    print(study['name'],(full[:,3]>late[:,3]).sum().item(),raw.size(1),
          (y[:,[3,7]]-z[:,[3,7]]).square().mean().sqrt().item())
