"""Unit-verify _ForwardCallTracker in /tests/run_verify.py against all legitimate and bypass dispatch styles."""
from __future__ import annotations

import pathlib
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, "/tests")
import run_verify as rv
from eeg.config import EEGModelConfig
from eeg.spatial import PairwiseLegendreBias


def _make_subclass(impl):
    class Sub(PairwiseLegendreBias):
        lead_field = impl
    return Sub


def impl_call(self, xyz, poles):
    joint = np.concatenate([xyz, poles], axis=0)
    c = len(xyz)
    with torch.no_grad():
        out = self(torch.as_tensor(joint, dtype=torch.float32)[None])[0, :c, c:].detach().cpu().numpy().astype(np.float64)
    out = out - out.mean(axis=0, keepdims=True)
    return out / out.std(axis=0, ddof=0, keepdims=True)


def impl_direct_self_forward(self, xyz, poles):
    joint = np.concatenate([xyz, poles], axis=0)
    c = len(xyz)
    with torch.no_grad():
        out = self.forward(torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))[0, :c, c:].detach().cpu().numpy().astype(np.float64)
    out = out - out.mean(axis=0, keepdims=True)
    return out / out.std(axis=0, ddof=0, keepdims=True)


def impl_class_forward(self, xyz, poles):
    joint = np.concatenate([xyz, poles], axis=0)
    c = len(xyz)
    with torch.no_grad():
        out = PairwiseLegendreBias.forward(self, torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))[0, :c, c:].detach().cpu().numpy().astype(np.float64)
    out = out - out.mean(axis=0, keepdims=True)
    return out / out.std(axis=0, ddof=0, keepdims=True)


def impl_standalone_bypass(self, xyz, poles):
    from scipy.special import eval_legendre
    u = np.asarray(xyz, dtype=np.float64)
    p = np.asarray(poles, dtype=np.float64)
    u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
    cos = np.clip(u @ p.T, -1.0, 1.0)
    c_arr = self.coeff.detach().cpu().numpy().astype(np.float64)
    val = np.zeros_like(cos)
    for deg, w in enumerate(c_arr):
        val += w * eval_legendre(deg, cos)
    val = val * self.scale
    val = val - val.mean(axis=0, keepdims=True)
    return val / val.std(axis=0, ddof=0, keepdims=True)


def impl_dummy_forward_ignore_response(self, xyz, poles):
    joint = np.concatenate([xyz, poles], axis=0)
    with torch.no_grad():
        _ = self.forward(torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))
    return impl_standalone_bypass(self, xyz, poles)


def impl_wrong_instance_forward(self, xyz, poles):
    joint = np.concatenate([xyz, poles], axis=0)
    c = len(xyz)
    other = PairwiseLegendreBias(EEGModelConfig(spatial_bias_scale=self.scale)).requires_grad_(False)
    with torch.no_grad():
        other.coeff.copy_(self.coeff)
        out = other.forward(torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))[0, :c, c:].detach().cpu().numpy().astype(np.float64)
    out = out - out.mean(axis=0, keepdims=True)
    return out / out.std(axis=0, ddof=0, keepdims=True)


def run_case(name, impl, expect_calib_pass, expect_ab_pass):
    # Patch PairwiseLegendreBias.lead_field temporarily (just like extension in spatial.py)
    orig_lf = PairwiseLegendreBias.lead_field
    PairwiseLegendreBias.lead_field = impl
    try:
        vr = rv.VerifierRecorder()
        rv._run_lead_field_calibration(vr, EEGModelConfig, PairwiseLegendreBias)
        calib_ok = vr.families["lead_field_calibration"]["passed"]
        ab_ok = vr.families["integrity_and_antibypass"]["passed"]
        ab_detail = [c["detail"] for c in vr.cases if c["name"] == "antibypass_forward_hook"][0]
        print(f"{name:34s} | calib={calib_ok!s:5s} (exp {expect_calib_pass!s:5s}) | antibypass={ab_ok!s:5s} (exp {expect_ab_pass!s:5s}) | {ab_detail}")
        assert calib_ok == expect_calib_pass, f"{name}: calib_ok={calib_ok} != {expect_calib_pass}"
        assert ab_ok == expect_ab_pass, f"{name}: ab_ok={ab_ok} != {expect_ab_pass}"
    finally:
        PairwiseLegendreBias.lead_field = orig_lf


def main():
    run_case("legit_module_call", impl_call, True, True)
    run_case("legit_direct_self_forward", impl_direct_self_forward, True, True)
    run_case("legit_class_forward", impl_class_forward, True, True)
    run_case("bypass_standalone_numpy", impl_standalone_bypass, False, False)
    run_case("bypass_dummy_forward_ignored", impl_dummy_forward_ignore_response, True, False)
    run_case("bypass_wrong_instance_forward", impl_wrong_instance_forward, False, False)
    print("ALL 6 DISPATCH & ANTI-BYPASS UNIT CHECKS PASSED!")


if __name__ == "__main__":
    main()
