from pathlib import Path
import re
out=Path('../../tasks')/Path.cwd().name/'environment'
src=Path('upstream-repo')
(out/'LICENSE').write_bytes((src/'LICENSE').read_bytes())
raw=(src/'base_model/diffusion_model_no_compress_final.py').read_text().splitlines()
s='''"""Four-slot waveform network. See LICENSE."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


'''+'\n'.join(raw[18:278])
s=re.sub("        '''.*?'''","",s,flags=re.S)
s=re.sub(r' *#.*','',s)
s=s[:s.index('class Unsqueeze')]+s[s.index('class diff_CSDI'):]
s=s.replace('diff_CSDI','Backbone').replace('in_channels, 48','in_channels, out_channels // 6').replace('SignalEncoder().','SignalEncoder(out_channels=self.channels).').replace('out_channels = 128','out_channels = 48').replace('activation="gelu"','activation="gelu", dropout=0.0').replace('num_layers=layers)','num_layers=layers, enable_nested_tensor=False)').replace('.to(device).to(device)', '.to(device)')
s=s.replace('        self.feature_layer = get_torch_trans(heads=nheads, layers=1, channels=channels).to(device)','        self.register_buffer("clock", self.time_embedding(256, channels).T.contiguous().to(device), persistent=False)')
s=s.replace('y = x + diffusion_emb','y = x + diffusion_emb + self.clock')
s=s[:s.index('        time_embed = self.time_embedding')]+'''        time_info = self.cond_projection(self.clock.unsqueeze(0))
'''+s[s.index('        y = y + time_info'):]
s=re.sub(r'\n( *\n)+', '\n\n', s)
(out/'network.py').write_text(s)
