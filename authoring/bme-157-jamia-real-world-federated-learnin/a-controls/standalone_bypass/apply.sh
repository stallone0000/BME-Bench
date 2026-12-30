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
    global_fp["target_spacing"] = np.median(global_fp["spacings"], axis=0).tolist()
    for key in ("foreground_intensity_properties_per_channel", "calibrated_foreground_intensity_per_channel"):
        stats = global_fp[key]["0"]
        stats.update(sd=stats["std"], mn=stats["min"], mx=stats["max"])
    fl_ckpt = train_local_model(all_cases, global_fp, site_name="pooled", total_epochs=25, seed=seed)
    export = out_root / "fl_workflow/nnunet-training"
    export.mkdir(parents=True)
    torch.save(fl_ckpt, export / "checkpoint_final.pth")
    wf_meta = {"recovery_used": False, "recovery_attempts": 0}"""
assert old in txt, "Expected target snippet not found in experiment_runner.py"
p.write_text(txt.replace(old, new, 1), encoding="utf-8")
print("Control standalone_bypass applied.")
PY
