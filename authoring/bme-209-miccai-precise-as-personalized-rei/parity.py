import types
import sys
import torch
import numpy as np
from pathlib import Path
from afa.reader import load_reader
from afa.study import Reader
from afa.exam import Exam
from profiles import scenario

torch.set_num_threads(2)
torch.manual_seed(0)
orig = types.ModuleType("afa.utils")
orig.torch = torch
src = Path("/original/afa/utils.py").read_text()
exec(src[src.index("def mask_as_study"):src.index("class Profiler")],orig.__dict__)
sys.modules["afa.utils"] = orig
cls = {}
exec(Path("/original/afa/classifiers/proto_as_sim_former.py").read_text(),cls)
m = cls["ProtoASSimFormer"]()
m.load_state_dict(torch.load("/original/afa/classifiers/checkpoints/proto_as_sim_former.pth",map_location="cpu",weights_only=True))
m.eval()
reader = load_reader(Reader)
assert all(torch.equal(a,b) for a,b in zip(m.state_dict().values(),reader.state_dict().values()))
for seed in [1681729,1246319163]:
    err = 0
    closest = 100
    over = []
    for i in range(12):
        data = scenario(i,seed)
        logits = reader.predict(data["bank"])
        with torch.no_grad():
            batch = torch.cartesian_prod(*[torch.arange(5)]*4)
            studies = torch.tensor(data["bank"])[torch.arange(4),batch]
            mask,_,masked = orig.mask_as_study(studies,video_idx=[])
            out = m(masked,mask)[0].numpy()
            err = max(err,np.abs(out-logits.reshape(-1,3)).max())
            s = np.sort(out,axis=1)
            closest = min(closest,(s[:,2]-s[:,1]).min())
        e = Exam(data,logits)
        e.joint()
        over.append(sum(int((~legal).sum()) for _,_,legal in e.edges))
    print(seed,"max_abs",err,"closest",closest,"forbidden edges",over)
