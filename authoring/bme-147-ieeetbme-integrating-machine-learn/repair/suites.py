"""Apply the identical blind evaluator to the original dev trials and fresh phantoms."""
import json, sys
from pathlib import Path
import numpy as np
from generate_suite import get_16_regime_configs, generate_regime_ground_truth, synthesize_observed_inputs
out = Path('/out')
seed=int(sys.argv[2]) if len(sys.argv)>2 else 20261230147
fresh = sys.argv[1]!='dev'
rng = np.random.default_rng(seed)
manifest=[]
for i,c in enumerate(get_16_regime_configs()):
    rid=c['regime_id']
    dest=out/rid
    dest.mkdir(exist_ok=True)
    if fresh:
        c['mass_kg'] *= rng.uniform(.96,1.04)
        c['height_m'] *= rng.uniform(.99,1.01)
        c['yaw_deg'] = rng.uniform(-170,170)
        c['xz_offset'] = rng.uniform(-2,2,size=2)
        c['speed_mps'] *= rng.uniform(.98,1.02)
        if c['treadmill_speed_mps']>0:
            c['treadmill_speed_mps']=c['speed_mps']
        # Keep the trial, perturbations and pathology. A non-walking local
        # optimum is regenerated at the original anthropometry and speed.
        suffixes = rng.choice(['','_study','_study_offsetRemoved'], size=21)
        if len(sys.argv)>3 and i % 2 != int(sys.argv[3]):
            continue
        def walking(gt):
            peaks=[gt["grf_"+leg][1].max()/gt["model"].bw_N for leg in "lr"]
            print(rid,"peaks",peaks,flush=True)
            return min(peaks) > .65 and max(peaks) < 1.8
        try:
            gt=generate_regime_ground_truth(c)
            valid=walking(gt)
        except RuntimeError:
            valid=False
        if not valid:
            original=get_16_regime_configs()[i]
            for key in ("mass_kg","height_m","speed_mps","treadmill_speed_mps"):
                c[key]=original[key]
            gt=generate_regime_ground_truth(c)
            assert walking(gt)
        suffixes=iter(suffixes)
        synthesize_observed_inputs(gt,c,str(dest/'trial'),seed+37*i)
        # Mixed marker spellings, with independently randomized export variants.
        path=dest/'trial'/'markers.trc'
        lines=path.read_text().splitlines(keepends=True)
        fields=lines[3].split('\t')
        for j in range(2,len(fields)):
            if fields[j].strip():
                fields[j]=fields[j].rstrip() + next(suffixes)
        lines[3]='\t'.join(fields).rstrip('\n')+'\n'
        path.write_text(''.join(lines))
        gt={k:v for k,v in gt.items() if isinstance(v,np.ndarray)}
    else:
        (dest/'trial').symlink_to('/devdata/suite_dev/trials/'+rid)
        gt=dict(np.load('/devdata/suite_dev/ground_truth/'+rid+'_gt.npz'))
    np.savez(dest/'gt.npz', **gt, v_belt_xz_true=gt['v_belt_xz'])
    print(rid,flush=True)
    manifest.append(dict(id=rid, family="stress"))
if fresh:
    manifest=[dict(id=c["regime_id"],family="stress") for c in get_16_regime_configs()]
(out/'manifest.json').write_text(json.dumps(dict(seed=seed if fresh else 202601,regimes=manifest),indent=2))
