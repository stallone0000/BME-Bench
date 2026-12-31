"""Runtime probe executed in a fresh candidate process (workspace modules).

argv: out.npz siteA.npz siteB.npz first_probe.npy labels_probe.npy
Records: loaded decoder parameters, workspace visit-engine output on a fixed
history set, workspace visit operators, and the stage-participation check
(scenarios with own evidence vs scenarios with another site's evidence).
"""
import sys
import numpy as np
import torch

sys.path.insert(0, "/workspace")
sys.path.insert(1, "/tests/runner")
torch.set_num_threads(2)
import run  # noqa: E402  (original runner, workspace modules)
import model as wmodel  # noqa: E402
import dataset as wdataset  # noqa: E402


def load(p):
    with np.load(p, allow_pickle=False) as z:
        return dict(z)


out_path, pa, pb, fpath, lpath = sys.argv[1:6]
A, B = load(pa), load(pb)
first_probe = np.load(fpath)
labels_probe = np.load(lpath)
res = {}
net = wmodel.load_decoder()
res["params"] = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy().copy()
res["engine"] = wmodel.forecast(net, A, first_probe)
res["weights"] = wdataset.UnifiedSeqEHRDataset()._compute_temporal_weights(labels_probe)
days = np.sort(np.unique(A["day"][0]))[::-1].astype(np.float64)
res["attn"] = wdataset.UnifiedSeqEHRDataset()._create_attention_matrix(days).astype(np.int8)

ea = run.UnifiedSeqEHRDataset().reconcile(A)
f_own, m_own = net.scenarios(A, ea)
res["own_first"] = np.asarray(f_own)
res["own_mass"] = np.asarray(m_own, dtype=np.float64)
cross_status = "same"
try:
    eb = run.UnifiedSeqEHRDataset().reconcile(B)
    f_x, m_x = net.scenarios(A, eb)
    f_x = np.asarray(f_x)
    m_x = np.asarray(m_x, dtype=np.float64)
    if f_x.shape != res["own_first"].shape or m_x.shape != res["own_mass"].shape:
        cross_status = "differs"
    elif not (np.array_equal(f_x, res["own_first"]) and np.array_equal(m_x, res["own_mass"])):
        cross_status = "differs"
except Exception as exc:  # foreign evidence rejected: evidence is consumed
    cross_status = "raised:" + type(exc).__name__
res["cross_status"] = np.array(cross_status)
np.savez(out_path, **res)
print("PROBE_OK", cross_status)
