"""Minimal public smoke check verifying interface, encrypted round orchestration, and output schema ONLY."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fedrad.runtime.experiment_runner import run_three_scenario_benchmark


def main() -> None:
    smoke_dir = Path(__file__).resolve().parent / "smoke_basic"
    assert (smoke_dir / "manifest.json").exists(), f"Missing smoke fixture at {smoke_dir}"

    with tempfile.TemporaryDirectory(prefix="fedrad_smoke_") as td:
        res = run_three_scenario_benchmark(str(smoke_dir), td, seed=7)
        assert res["regime_id"] == "smoke_basic"
        audit = res["backend_audit"]
        assert audit["all_transfers_encrypted"], f"Encryption audit failed: {audit['encryption_failures']}"
        assert len(audit["privacy_violations"]) == 0, f"Privacy violations: {audit['privacy_violations']}"
        assert -2 in audit["rounds_submitted"] and -1 in audit["rounds_submitted"]
        assert "Spec_FL" in res["scenario1_personalization"]["ranks"]
        assert "FL_leave_out" in res["scenario2_gen_no_local"]["ranks"]
        assert "Spec_FL_leave_out" in res["scenario3_gen_with_local"]["ranks"]

        pred_files = list((Path(td) / "predictions").rglob("*.nii.gz"))
        assert len(pred_files) > 0, "No predicted 3D NIfTI masks produced"
        print(
            f"SMOKE OK: {len(pred_files)} NIfTI predictions, "
            f"encrypted={audit['all_transfers_encrypted']}, "
            f"privacy_violations={len(audit['privacy_violations'])}, "
            f"S1 Spec_FL rank={res['scenario1_personalization']['ranks']['Spec_FL']:.2f}"
        )


if __name__ == "__main__":
    main()
