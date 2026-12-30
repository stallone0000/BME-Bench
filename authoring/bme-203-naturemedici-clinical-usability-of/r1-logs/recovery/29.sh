python3 - <<'PY'
from pathlib import Path
p = Path("panel_allocation.py")
s = p.read_text()
s = s.replace("    basis = basis[:, singular_values > singular_values.max() * (len(pairs) * torch.finfo(scores.dtype).eps)]",
              """    tolerance = singular_values.max() * len(pairs) * torch.finfo(scores.dtype).eps
    basis = basis[:, singular_values > tolerance]""")
s = s.replace("    residual = differences - basis @ (basis.T @ differences)",
              """    # The projected term sums to zero under every balanced orientation.
    residual = differences - basis @ (basis.T @ differences)""")
p.write_text(s)
PY
python3 - <<'PY'
import itertools
import torch
from att_mil import MultiModal_Mixed_Attention_MIL
from panel_allocation import allocate_panel

torch.manual_seed(725)
torch.set_num_threads(2)
with torch.inference_mode():
    # Sparse alternating graph with no 2-, 3-, or 4-edge cycles.
    for repeat in (1, 3):
        code = torch.tensor([(a, (a+1) % 8) for a in range(8)]).repeat(repeat, 1).flatten()
        pairs = torch.arange(code.numel()).reshape(-1,2)
        mask = torch.cat((torch.ones(len(code),1,dtype=torch.bool),
                          (code[:,None] & torch.tensor([1,2,4])) != 0), 1)
        scores = torch.randn(len(code),4,12,dtype=torch.double)
        b = allocate_panel(scores,mask,pairs)
        left, right = pairs[range(len(pairs)), b], pairs[range(len(pairs)), 1-b]
        assert torch.equal(code[left].bincount(minlength=8),code[right].bincount(minlength=8))

    # Exact small orientation against explicit enumeration.
    n = 8
    p = torch.arange(2*n).reshape(-1,2)
    mask = torch.ones(2*n,4,dtype=torch.bool)
    score = torch.randn(2*n,4,12,dtype=torch.double)
    d = (score[p[:,0]] - score[p[:,1]]).reshape(n,48)
    scales = d.square().sum(0)
    survival = scales[12:24].reshape(4,3)
    survival.copy_(torch.maximum(survival,.4*survival.mean(0)))
    v = torch.tensor(list(itertools.product((-1.,1.), repeat=n)),dtype=torch.double)
    relative = ((v@d).square() / scales).reshape(-1,4,12).mean(2)
    relative /= torch.tensor([.0145,.01595,.0152,.0144],dtype=torch.double)
    quality = .72*relative.mean(1)+.28*relative.amax(1)
    alloc = allocate_panel(score,mask,p)
    found = (v==(1-2*alloc)).all(1)
    torch.testing.assert_close(quality[found][0],quality.min())
    print("Long-cycle balance and exact small-cohort search passed")
PY
ls -a /workspace
