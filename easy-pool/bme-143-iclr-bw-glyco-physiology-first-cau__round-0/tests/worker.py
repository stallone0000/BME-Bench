import inspect
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(__file__))
output = sys.stdout.buffer
sys.stdout = sys.stderr

import physiology as _phys

_ORIG_RK2 = _phys.physio_step_rk2
_ORIG_PARAMS = _phys.PhysioParams
_ORIG_KIN = _phys.kinetics

from observer import Observer
from controller import Controller, ControllerInput


def _verify_integrity() -> None:
    if (
        _phys.physio_step_rk2 is not _ORIG_RK2
        or _phys.PhysioParams is not _ORIG_PARAMS
        or _phys.kinetics is not _ORIG_KIN
    ):
        raise RuntimeError("physiology module symbols were modified")
    expected_lines = (
        (Observer, "__init__", 7),
        (Observer, "reset", 11),
        (Observer, "inject_announced_meal", 17),
        (Controller, "__init__", 16),
        (Controller, "act", 25),
    )
    for cls, name, lineno in expected_lines:
        fn = cls.__dict__.get(name)
        code = getattr(fn, "__code__", None)
        if fn is None or getattr(code, "co_firstlineno", None) != lineno:
            raise RuntimeError(f"fixed method {cls.__name__}.{name} was overridden")
    step_params = list(inspect.signature(Observer.step).parameters.keys())
    if step_params != ["self", "cgm", "prev_u_rate", "dt", "announced_carbs_g", "step_idx"]:
        raise RuntimeError(f"Observer.step signature changed: {step_params}")
    infuse_params = list(inspect.signature(Controller.infuse).parameters.keys())
    if infuse_params != ["self", "inp", "estimates"]:
        raise RuntimeError(f"Controller.infuse signature changed: {infuse_params}")


_verify_integrity()
output.write(b"OK\n")
output.flush()

n_steps = int(sys.argv[1])
while True:
    profile = sys.stdin.buffer.read(56)
    if not profile:
        break
    if len(profile) != 56:
        raise RuntimeError("truncated profile")
    model = Controller(*struct.unpack("<7d", profile))
    if not isinstance(model, Controller) or "act" in model.__dict__:
        raise RuntimeError("Controller instance tampered")
    obs_obj = getattr(model, "observer", None)
    if obs_obj is None or not isinstance(obs_obj, Observer):
        raise RuntimeError("Controller.observer tampered")
    if "reset" in obs_obj.__dict__ or "inject_announced_meal" in obs_obj.__dict__:
        raise RuntimeError("Observer instance tampered")
    for k in range(n_steps):
        raw = sys.stdin.buffer.read(16)
        if len(raw) != 16:
            raise RuntimeError("truncated step input")
        cgm, carbs = struct.unpack("<2d", raw)
        obs = ControllerInput(cgm, 5.0, carbs, k)
        res = model.act(obs)
        if "act" in model.__dict__:
            raise RuntimeError("Controller.act shadowed at runtime")
        output.write(struct.pack("<4d", *res))
        output.flush()
