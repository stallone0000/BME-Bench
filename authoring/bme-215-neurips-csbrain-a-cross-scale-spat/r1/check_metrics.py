import torch
import numpy as np
from run_verifier import admissible, check_scores, RecorderAudit, LIMITS, AXES
from workloads import REGIME_SPECS, generate_boundary_cases, build_recording
from ref_firmware import ReferenceFirmware, LABELS

torch.set_num_threads(1)
fw = ReferenceFirmware()
edges = []
for chain in ('Fp1 F7 T3 T5 O1', 'Fp2 F8 T4 T6 O2', 'Fp1 F3 C3 P3 O1',
              'Fp2 F4 C4 P4 O2', 'Fz Cz Pz'):
    nums = [LABELS.index(s) for s in chain.split()]
    edges += list(zip(nums, nums[1:]))
assert len(edges) == 18

def features(x, mask):
    a = x[0].numpy().astype(float)
    m = mask[0].numpy()
    return {
        'W': a[m],
        'V': a[~m],
        'D': np.diff(a[m], axis=-1),
        'S': np.abs(np.fft.fft(a[m])[:,8:31]),
        'B': np.concatenate([(a[i] - a[j])[m[i] | m[j]] for i,j in edges]),
        'Z': fw.forward(x).detach().numpy()[...,:16].astype(float)
    }

for c in [build_recording(s, fw, 77) for s in REGIME_SPECS] + generate_boundary_cases(fw):
    raw, target, lost = (c[k] for k in ['raw', 'complete', 'lost'])
    assert admissible(raw, lost, target) < 1e-6
    assert target.abs().max() <= .88 and target.mean(1).abs().max() < 1e-6
    assert admissible(raw, lost, raw * 1.7) > 1e-3
    assert admissible(raw, lost, raw.roll(3,-1)) > 1e-3
    altered = raw.clone()
    e, p = (~lost[0]).nonzero()[0]
    altered[0,e,p] = raw[0,e,p].roll(1)
    if (~lost[0,int(e%2)::2,p]).sum() > 1:
        assert admissible(raw,lost,altered) > 1e-3
    altered = .65*target + .35*raw
    predicted = features(altered, lost)
    reference = features(target, lost)
    actual = fw.evaluate_recovery_metrics(altered, target, lost, c['intact_backup'])
    for axis in AXES:
        expected = np.linalg.norm(predicted[axis] - reference[axis])/np.linalg.norm(reference[axis])
        assert abs(expected-actual[axis]) < 1e-10, (axis, expected, actual[axis])
    print(c['name'], 'OK')
for i,limits in enumerate(LIMITS):
    values = dict(zip(AXES, limits))
    audit = RecorderAudit()
    check_scores(audit, [values], i, 'boundary')
    assert audit.cases[-1]['pass']
    for k in AXES:
        check_scores(audit, [{**values, k:np.nextafter(values[k], np.inf)}], i, 'above')
        assert audit.cases[-1]['detail']['failed_axes'] == [k]
print('Independent NumPy comparisons, physical trace checks and all 36 inclusive threshold checks passed')
