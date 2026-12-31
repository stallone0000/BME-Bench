from pathlib import Path
import sys,re
dest=Path(sys.argv[1])
def part(file,a,b=None):
    lines=Path('upstream-repo/voxelmorph/'+file+'.py').read_text().splitlines()[a-1:b]
    return '\n'.join(l.split('#')[0].rstrip() for l in lines if l.split('#')[0].strip())+'\n\n'
dest.joinpath('layers.py').write_text((part('torch/layers',1,49)+part('torch/layers',95,115)+part('torch/layers',261)).replace('meshgrid(vectors)',"meshgrid(*vectors, indexing='ij')").replace('mode=self.mode)',"mode=self.mode, padding_mode='border')",1))
net=lambda a,b=None:part('torch/networks',a,b)
cell=net(7656,7706).replace('.cuda()','').replace('nn.Parameter(torch.zeros(1, num_filter, self._state_height, self._state_width,self._state_depth))','0.')
cell=re.sub(r'torch.zeros\(\(inputs.size.*?dtype=torch.float\)', 'torch.zeros_like(inputs)',cell,flags=re.S)
unet='class EncoderDecoder(nn.Module):\n    def __init__(self):\n        super().__init__()\n        ndims = 3\n        self.enc_nf = [16, 32, 32, 32]\n        self.dec_nf = [32, 32, 32, 32, 32, 16, 16]\n'+net(9538)
unet=unet[0:unet.index('        self.dec_nf = [32, 32, 32, 32, 32, 16, 16]')+len('        self.dec_nf = [32, 32, 32, 32, 32, 16, 16]')]+'\n'+unet[unet.index('        self.upsample ='):]
dest.joinpath('backbone.py').write_text('import torch\nfrom torch import nn\n\n'+net(220,238)+cell+unet.replace('== None','is None').replace('==None',' is None'))
Path(sys.argv[2],'geometry.py').write_text('import numpy as np\n'+part('py/utils',353).replace('nd.volsize2ndgrid(volshape)','np.indices(volshape)'))
