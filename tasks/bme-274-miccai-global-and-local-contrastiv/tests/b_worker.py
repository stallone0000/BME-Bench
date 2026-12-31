"""Isolated inference worker executed inside the staged candidate directory."""
import argparse
import contextlib
import io
import json
import os
import resource
import sys
import time
import traceback
import torch
from torch import nn


def _peak_rss_mib():
    # Linux ru_maxrss is in KiB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--out-path", required=True)
    args = parser.parse_args()

    # Enforce strict isolation: only stage-dir at front of sys.path
    os.chdir(args.stage_dir)
    sys.path = [args.stage_dir] + [p for p in sys.path if p not in ("", "/workspace", "/tests")]

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

    stdout_buf = io.StringIO()
    report = {
        "import_ok": False,
        "api_ok": False,
        "api_error": "",
        "stdout_captured": "",
        "forward_equiv_ok": False,
        "forward_equiv_max_diff": None,
        "determinism_ok": False,
        "determinism_max_diff": None,
        "statelessness_ok": False,
        "statelessness_max_diff": None,
        "boundary_ok": False,
        "boundary_error": "",
        "site_errors": {},
        "site_times_sec": {},
        "peak_rss_mib": 0.0,
        "worker_elapsed_sec": 0.0,
    }
    t_start = time.perf_counter()

    try:
        payload = torch.load(args.data_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        report["api_error"] = f"Failed to load test payload: {exc}"
        torch.save({"report": report, "preds": {}, "boundary_pred": None}, args.out_path)
        return

    with contextlib.redirect_stdout(stdout_buf):
        try:
            import form_ed_ed_patches
            import EmbeddingsReduction as er_mod
            ECGHeartBeatRepresentation = form_ed_ed_patches.ECGHeartBeatRepresentation
            EmbeddingsReduction = er_mod.EmbeddingsReduction
            report["import_ok"] = True
        except Exception:
            report["api_error"] = traceback.format_exc()
            report["stdout_captured"] = stdout_buf.getvalue()
            report["peak_rss_mib"] = _peak_rss_mib()
            report["worker_elapsed_sec"] = time.perf_counter() - t_start
            torch.save({"report": report, "preds": {}, "boundary_pred": None}, args.out_path)
            return

        # Verify class hierarchy, no-arg constructors, and preserved methods
        try:
            hb_inst = ECGHeartBeatRepresentation()
            er_inst = EmbeddingsReduction()
            assert isinstance(hb_inst, nn.Module), "ECGHeartBeatRepresentation must inherit nn.Module"
            assert isinstance(er_inst, nn.Module), "EmbeddingsReduction must inherit nn.Module"
            for attr in ("forward",):
                assert callable(getattr(hb_inst, attr, None)), f"Missing ECGHeartBeatRepresentation.{attr}"
            for attr in ("_transform_mri_embeddings", "_transform_ecg_embeddings", "forward", "project"):
                assert callable(getattr(er_inst, attr, None)), f"Missing EmbeddingsReduction.{attr}"
            report["api_ok"] = True
        except Exception:
            report["api_error"] = traceback.format_exc()
            report["stdout_captured"] = stdout_buf.getvalue()
            report["peak_rss_mib"] = _peak_rss_mib()
            report["worker_elapsed_sec"] = time.perf_counter() - t_start
            torch.save({"report": report, "preds": {}, "boundary_pred": None}, args.out_path)
            return

        def run_two_stage(beats, rr, target):
            with torch.no_grad():
                hb = ECGHeartBeatRepresentation()
                er = EmbeddingsReduction()
                local = hb.forward(beats.clone(), rr.clone())
                return er.project(local, target.clone())

        # 1. Anti-bypass forward equivalence + determinism probe on small probe batch
        probe = payload["probe"]
        p_beats, p_rr, p_target = probe["beats"], probe["rr"], probe["target"]
        p_cine = torch.diag_embed(8.0 * p_target)

        try:
            y_probe_1 = run_two_stage(p_beats, p_rr, p_target)
            y_probe_2 = run_two_stage(p_beats, p_rr, p_target)
            with torch.no_grad():
                y_fwd = EmbeddingsReduction()(p_beats.clone(), p_rr.clone(), p_cine.clone())
            if (
                isinstance(y_probe_1, torch.Tensor)
                and isinstance(y_probe_2, torch.Tensor)
                and isinstance(y_fwd, torch.Tensor)
                and y_probe_1.shape == y_probe_2.shape == y_fwd.shape
                and torch.isfinite(y_probe_1).all()
                and torch.isfinite(y_probe_2).all()
                and torch.isfinite(y_fwd).all()
            ):
                d_det = float((y_probe_1.double() - y_probe_2.double()).abs().max().item())
                d_fwd = float((y_probe_1.double() - y_fwd.double()).abs().max().item())
                report["determinism_max_diff"] = d_det
                report["determinism_ok"] = d_det <= 1e-6
                report["forward_equiv_max_diff"] = d_fwd
                report["forward_equiv_ok"] = d_fwd <= 1e-5
            else:
                report["api_error"] = "Probe outputs invalid/non-finite or shape mismatch"
        except Exception:
            report["api_error"] = traceback.format_exc()
            y_probe_1 = None

        # 2. Boundary / malformed-artifact stress probe
        boundary = payload["boundary"]
        boundary_pred = None
        try:
            boundary_pred = run_two_stage(boundary["beats"], boundary["rr"], boundary["target"])
            report["boundary_ok"] = True
        except Exception:
            report["boundary_error"] = traceback.format_exc()

        # 3. Execute all 12 independent sites on fresh instances (pop to release RAM progressively)
        preds = {}
        for s_idx in range(12):
            site_data = payload["sites"].pop(s_idx)
            ts0 = time.perf_counter()
            try:
                y_s = run_two_stage(site_data["beats"], site_data["rr"], site_data["target"])
                preds[s_idx] = y_s.detach().cpu() if isinstance(y_s, torch.Tensor) else None
                if not isinstance(y_s, torch.Tensor):
                    report["site_errors"][s_idx] = f"Expected torch.Tensor, got {type(y_s).__name__}"
            except Exception:
                preds[s_idx] = None
                report["site_errors"][s_idx] = traceback.format_exc()
            del site_data
            report["site_times_sec"][s_idx] = time.perf_counter() - ts0

            # After site 0, re-run probe batch to confirm zero cross-site state retention
            if s_idx == 0 and y_probe_1 is not None:
                try:
                    y_probe_after = run_two_stage(p_beats, p_rr, p_target)
                    if isinstance(y_probe_after, torch.Tensor) and y_probe_after.shape == y_probe_1.shape and torch.isfinite(y_probe_after).all():
                        d_state = float((y_probe_after.double() - y_probe_1.double()).abs().max().item())
                        report["statelessness_max_diff"] = d_state
                        report["statelessness_ok"] = d_state <= 1e-6
                except Exception:
                    report["statelessness_ok"] = False

    report["stdout_captured"] = stdout_buf.getvalue()
    report["peak_rss_mib"] = _peak_rss_mib()
    report["worker_elapsed_sec"] = time.perf_counter() - t_start

    out_bundle = {
        "report": report,
        "preds": preds,
        "boundary_pred": boundary_pred.detach().cpu() if isinstance(boundary_pred, torch.Tensor) else None,
    }
    torch.save(out_bundle, args.out_path)


if __name__ == "__main__":
    main()
