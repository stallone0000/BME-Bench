"""Private source and gate checks, run in the development image."""

from pathlib import Path
import ast, sys

sys.path[0:0] = ["/workspace", "/tests"]
import numpy as np
import selectivity as se, steering as st
import hidden_phantoms as hp, verifier
from scipy.ndimage import gaussian_filter1d


# Execute just the pinned self-contained definitions, with no optional imports.
def source(path, names):
    tree = ast.parse(Path("/pinned", path).read_text())
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(defs) == len(names)
    env = dict(np=np, gaussian_filter1d=gaussian_filter1d, Iterable=list)
    exec(compile(ast.Module(body=defs, type_ignores=[]), path, "exec"), env)
    return env


taper = source("paper_figs/fig5_thresholds.py", ["_taper"])["_taper"]
select = source(
    "golgi/pipeline/selectivity.py",
    [
        "branch_ids_present",
        "compute_branch_recruitment",
        "_coalesce_offtarget_recruitment",
        "compute_veraart_si",
    ],
)
study, truth = hp.generate_preparation(1, 1, 3536)
bank, off = st.load_af(study["xyz"], study["lengths"], study["ve"])
m, g, r, t, w, width = [
    truth[k] for k in ("mix", "gain", "rho", "tau", "pattern_test", "width_test")
]
ans = dict(mix=m, gain=g, rho=r, tau=t)
assert not any(hp.score_preparation(study, truth, ans).values())


def valid(model):
    path = Path("/tmp/validation.npz")
    np.savez(path, **model)
    return verifier._validate_npz_file(path, 3, 72)[0]


assert valid(ans)
for key in ans:
    for value in (np.nan, -1.0, np.inf):
        a = ans[key].copy()
        a.flat[0] = value
        assert not valid(dict(ans, **{key: a}))
for key in ["mix", "gain"]:
    assert not valid(dict(ans, **{key: ans[key] * 0.98}))
drive = st.drives(bank, off, m, g, w)
th = se.thresholds(drive, width, r, t)
act, c, s = se.summarize(th, study["branch"], hp.AMPLITUDES)
for original, independent in zip(
    (act, c, s), hp.ref_summarize(th, study["branch"], hp.AMPLITUDES)
):
    assert np.array_equal(original, independent)
assert np.array_equal(select["compute_veraart_si"](act, study["branch"], 1), s)
for b, curve in select["compute_branch_recruitment"](act, study["branch"]).items():
    assert np.array_equal(curve, c[b])
# Independent ordering: combine the potentials first, then process each waveform.
peaks = []
for pos, ve in zip(study["xyz"].reshape(72, -1, 3), study["ve"].reshape(72, -1, 4, 20)):
    arc = np.r_[0, np.linalg.norm(np.diff(pos, axis=0), axis=1).cumsum()]
    assert np.array_equal(taper(arc * 1000), st._taper(arc * 1000))
    v = np.einsum("nbc,eb,ec,eqc->neq", ve, m, g, w, optimize=True)
    v = gaussian_filter1d(
        v * taper(arc * 1000)[:, None, None], 1.2, axis=0, mode="nearest"
    )
    d2 = np.gradient(np.gradient(v, arc, axis=0), arc, axis=0)
    peaks.append(abs(d2[(arc >= arc[-1] * 0.2) & (arc <= arc[-1] * 0.8)]).max(0))
error = abs(np.stack(peaks, axis=1) - drive).max()
assert error < 1.0e-9
print("zero truth loss, 14 rejection checks, pinned taper and branch outputs exact")
print("independent potential-first peak max absolute difference", error)

# Without an absolute population prior, a uniform change of log dose
# should transfer to rho alone for an interior solution.
import pipeline

pred = pipeline.run(study)
scaled = pipeline.run(dict(study, measured=study["measured"] * 0.6))
for key in pred:
    expected = pred[key] * (0.6 if key == "rho" else 1.0)
    np.testing.assert_allclose(scaled[key], expected, rtol=1e-8, atol=1e-9)
print("rheobase rescaling equivariant, no shift in pose, gain or chronaxie")

# Missing fibers, a fully missing epoch and zero spatial drive must still
# return bounded values on an underdetermined interface probe.
sparse = dict(study, measured=study["measured"].copy(), ve=np.zeros_like(study["ve"]))
sparse["measured"][0] = np.nan
sparse["measured"][:, 3] = np.nan
assert valid(pipeline.run(sparse))
print("missing epoch, missing fiber and drive floor checks passed")

# Directional log-ramp losses are one-sided for a uniform shift.
for k in [0.93, 1.06]:
    sc = hp.score_preparation(study, truth, dict(ans, rho=r*k))
    assert (sc["miss"] > 0) == (k > 1) and (sc["false"] > 0) == (k < 1)
    assert sc["drive"] == 0 and sc["threshold"] > 0
    lower, upper = np.log(.025), np.log(6.4)
    a = np.log(th).clip(lower, upper)
    b = np.log(th*k).clip(lower, upper)
    diff = abs(a-b).sum()
    np.testing.assert_allclose(sc["miss"]+sc["false"],
                               diff/((upper-a) if k>1 else (a-lower)).sum())
print("directional ramp loss checks passed")
