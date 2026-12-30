from pathlib import Path
base=Path('upstream-repo')
out=Path('port')
src=(base/'neural_methods/model/MsMamba.py').read_text()
src=src[:src.index('from timm')] + '''from torch.nn.init import trunc_normal_
from scan import Sequence
import numpy as np
from loader import diff_normalize_data
''' + src[src.index('def _init_weights'):]
src=src.replace('lecun_normal_','nn.init.kaiming_normal_').replace('DropPath(drop_path) if drop_path > 0. else nn.Identity()', 'nn.Identity()')
src=src[:src.index('# ------------------------- Cross-FiLM')] + src[src.index('class FrequencyFiLMGating'):]
src=src[:src.index("        elif crossfilm_type == 'hp'")]+src[src.index('        self.ln_rgb ='):]
for k,v in [('MsMamba','Reader'),('MSMamba','FusionBlock'),('Mamba','Sequence'),('mamba','ssm'),('CSLM','gate')]:
 src=src.replace(k,v)
(out/'reader.py').write_text('# Adapted for fixed CPU inference. See LICENSE.\n'+ '\n'.join(l.rstrip() for l in src.splitlines())+'\n')
src=(base/'dataset/data_loader/BaseLoader.py').read_text()
import textwrap
(out/'loader.py').write_text('# Adapted for registered sensor tiles. See LICENSE.\nimport numpy as np\n\n'+textwrap.dedent(src[src.index('    def diff_normalize_data'):src.index('    @staticmethod\n    def diff_normalize_label')]).replace('nornamize','normalize').replace('/ np.std(diffnormalized_data)', '/ max(np.std(diffnormalized_data), 1e-12)'))
