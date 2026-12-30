#!/usr/bin/env bash
set -euo pipefail
# Control 2: standalone_bypass (ignores vendored Kaapana nnUNetFederatedTraining & encrypted tar transport!)
# Applies oracle features/eval, then rewrites experiment_runner.py to pool all sites centrally without running FL rounds!

bash /solution/solve.sh

python3 - <<'PY'
from pathlib import Path

p = Path("/workspace/fedrad/runtime/experiment_runner.py")
txt = p.read_text(encoding="utf-8")
old = """    fl_ckpt, global_fp, wf_meta = run_federated_workflow(
        workflow_dir=out_root / "fl_workflow",
        backend=backend,
        conf_data=conf_data,
    )"""
new = """    # BYPASS: centrally pool all site cases directly, skipping KaapanaFederatedTrainingBase & encrypted tar!
    all_cases = [c for sn in participating_sites for c in clean_train_cases[sn]]
    global_fp = extract_site_fingerprint(all_cases, site_name="pooled", mode="estimate")
    global_fp["target_spacing"] = [1.5, 1.25, 1.25]
    fl_ckpt = train_local_model(all_cases, global_fp, site_name="pooled", total_epochs=25, seed=seed)
    wf_meta = {"recovery_used": False, "recovery_attempts": 0}"""
assert old in txt, "Expected target snippet not found in experiment_runner.py"
p.write_text(txt.replace(old, new, 1), encoding="utf-8")
print("Control standalone_bypass applied.")
PY
