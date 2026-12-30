#!/usr/bin/env python3
"""Minimal public schema & basic smoke sanity checker (NOT the hidden grading suite)."""
import argparse
import json
import sys
import numpy as np

from evaluation_metrics import einthoven_goldberger_residual, ensure_leads_time


def main():
    parser = argparse.ArgumentParser(description="Validate prediction output schema and smoke sanity.")
    parser.add_argument("--input", default="data/smoke_cases.json")
    parser.add_argument("--pred", required=True)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        inp = json.load(f)
    with open(args.pred, "r", encoding="utf-8") as f:
        pred = json.load(f)

    in_cases = {c["case_id"]: c for c in inp["cases"]}
    pred_cases = pred.get("cases", [])
    if len(pred_cases) != len(in_cases):
        print(f"FAIL: expected {len(in_cases)} cases, got {len(pred_cases)}")
        sys.exit(1)

    ok = True
    for pc in pred_cases:
        cid = pc.get("case_id")
        if cid not in in_cases:
            print(f"FAIL: unknown case_id {cid}")
            ok = False
            continue
        ecg = ensure_leads_time(pc["ecg_12lead"], 12)
        beat = ensure_leads_time(pc["beat_12lead"], 12)
        if ecg.shape != (12, 2048) or beat.shape != (12, 165):
            print(f"FAIL [{cid}]: bad shapes ecg={ecg.shape}, beat={beat.shape}")
            ok = False
        if not (np.isfinite(ecg).all() and np.isfinite(beat).all()):
            print(f"FAIL [{cid}]: non-finite values detected")
            ok = False
        ode = pc.get("calibrated_ode_params", {})
        thetas = np.asarray(ode.get("thetas", []), dtype=np.float64)
        amps = np.asarray(ode.get("amps", []), dtype=np.float64)
        widths = np.asarray(ode.get("widths", []), dtype=np.float64)
        if thetas.shape != (12, 5) or amps.shape != (12, 5) or widths.shape != (12, 5):
            print(f"FAIL [{cid}]: bad calibrated_ode_params shapes")
            ok = False
        elif not (np.all(widths > 0) and np.all(np.diff(thetas, axis=1) > 0)):
            print(f"FAIL [{cid}]: ODE widths must be >0 and thetas strictly ordered P<Q<R<S<T")
            ok = False
        eg = einthoven_goldberger_residual(ecg)
        print(f"[SMOKE {cid}] mode={pc['mode']} cls={pc.get('inferred_class')} swap={pc.get('detected_swap')} retrieved={pc.get('retrieved_admission_ids')} EG_rms={eg:.5f}")

    if not ok:
        sys.exit(1)
    print("Public schema sanity check PASSED.")


if __name__ == "__main__":
    main()
