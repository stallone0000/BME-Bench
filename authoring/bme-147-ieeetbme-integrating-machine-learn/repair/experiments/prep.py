from pathlib import Path
import runpy
t=next(Path('../../../tasks').glob('bme-147-*'))
v=t/'tests/evaluate_hidden.py'
s=v.read_text().replace('    v_belt_xz = tuple(float(x) for x in gt["v_belt_xz_true"].ravel())','''    belt = meta["treadmill_belt_velocity_xz"] if meta.get("gait_style") == "treadmill" else (0.0, 0.0)
    v_belt_xz = tuple(map(float, belt))''')
s=s.replace('            if not np.all(np.isfinite(data[k])):', '''            if data[k].dtype != np.float64:
                inv_errors.append(f"Expected float64 for {k}, got {data[k].dtype}")
            elif not np.all(np.isfinite(data[k])):''')
s=s.replace('            if diff > 1e-6:', '            if not np.isfinite(diff) or diff > 1e-6:')
s=s.replace('    invariants["time_err_s"] = time_err','''    invariants["time_err_s"] = time_err
    # Compare entire trajectories across independent verification runs.
    fingerprint = hashlib.sha256()
    for key in sorted(expected_shapes):
        fingerprint.update(data[key].tobytes(order="C"))''')
s=s.replace('        "passed": passed,','        "passed": passed,\n        "trajectory_sha256": fingerprint.hexdigest(),')
v.write_text(s)
a=Path('../a-controls')
# Preserve legacy controls for earlier report reproducibility.
Path("legacy").mkdir(exist_ok=True)
for f in a.glob('0[245]*sh'):
 f.rename(Path('legacy')/f.name)
b=runpy.run_path('../b-controls/run_controls.py')
for name,parts in [('02_standalone_bypass',{'pipeline':'CONTROL2_PIPELINE'}),('04_strong_competent_baseline',{'gait_events':'CONTROL4_GAIT_EVENTS','foot_contact_optimizer':'FIXED_FOOT_OPT','cop_predictor':'FIXED_COP_PREDICTOR','direct_collocation/hybrid_tracker':'CONTROL4_HYBRID_TRACKER','joint_loading':'FIXED_JOINT_LOADING'})]:
 file=a/(name+'.sh')
 code='''#!/usr/bin/env bash
# Reproduce the independent classical comparator without any oracle dependency.
set -euo pipefail
cd "${WORKSPACE_DIR:-/workspace}/gait_dynamics"
'''
 for mod,var in parts.items():
  code+=f"cat > {mod}.py <<'PY'\n"+b[var]+"\nPY\n"
 file.write_text(code)
 file.chmod(0o755)
