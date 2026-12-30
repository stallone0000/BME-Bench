import sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
torch.manual_seed(0)
torch.use_deterministic_algorithms(True)
sys.path[:0] = ["/workspace","/tests"]
from imaging import ImageModel, DatasetSuperpixelImage
from phantom import sample
from DataPath import DataPath
from run_parameter_images import ParameterImages
from tempfile import TemporaryDirectory

model=ImageModel().eval()
with torch.inference_mode(), TemporaryDirectory() as wd:
    for seed in (374256,530196702):
        for j in (11,9,1,5,8,0,2,3,4,6,7,10):
            for k in range(4):
                _,p,basis,mask=sample(Path(wd),seed,j,k)
                path=DataPath(Path(wd))
                _,c=ParameterImages([path]).compute(0)
                cubes = [np.exp(-v@basis.T) for v in (p,c)]
                batch = torch.cat([DatasetSuperpixelImage(torch.tensor(v,dtype=torch.float32),
                                   torch.from_numpy(mask))[0] for v in cubes])
                features, logits = model({"features":batch})
                print(seed,j,k,*[float((f[1]-f[0]).norm()/f[0].norm().clamp_min(1e-8))
                                for f in features],float((logits[1]-logits[0]).square().mean().sqrt()), flush=True)
