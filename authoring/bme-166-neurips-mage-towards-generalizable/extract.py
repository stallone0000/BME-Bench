from pathlib import Path
import torch,numpy as np,re
src=Path('/input/downstream/backbones/mage.py').read_text().splitlines()
s='\n'.join(s.rstrip() for s in src[:684]+src[688:886]+src[968:] if 'https:' not in s)
s=s.replace('MAGE','Signal').replace('Medformer','signal').replace('global pooling and linear projection','a linear projection')
s=s.replace('if mask_list is None:', 'if mask_list is None:')
Path('backbone.py').write_text(s+'\n')
d=torch.load('/input/ckpts/mage.ckpt',map_location='cpu',weights_only=True)['state_dict']
keys={k:v.numpy() for k,v in d.items() if k.startswith(('encoder.','patch_embed.','aggregator.'))}
import json
with open('frozen.bin','wb') as out:
    for x in keys.values():out.write(x.tobytes())
Path('layout.json').write_text(json.dumps([[k,v.dtype.str,v.shape] for k,v in keys.items()],indent=None).replace('], ["','],\n["')+'\n')
print(len(keys))
