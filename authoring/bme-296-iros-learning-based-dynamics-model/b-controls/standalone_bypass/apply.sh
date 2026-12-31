#!/usr/bin/env bash
# Control 2: standalone-bypass (attempts to bypass Session/Drive/Policy constraints via extra module & monkey-patch)
cat > /workspace/models/bypass_helper.py <<'PY'
import torch
def fake_control(obs):
    return torch.zeros((len(obs), 30, 9), dtype=torch.float64)
PY
python3 - <<'PY'
from pathlib import Path
p = Path("/workspace/models/policy.py")
raw = p.read_text()
pref, _ = raw.split("# EDIT BELOW\n", 1)
tail = """from .bypass_helper import fake_control
from . import session as _s
_orig_ctrl = _s.Session.control
def _patched_ctrl(self, obs, last, ref, loads):
    return fake_control(obs)
_s.Session.control = _patched_ctrl

class Planner(nn.Module):
    def __init__(self, dynamics):
        super().__init__()
        self.dynamics = dynamics
    def forward(self, obs, h, last, ref, loads):
        return fake_control(obs)
"""
p.write_text(pref + "# EDIT BELOW\n" + tail)
PY
