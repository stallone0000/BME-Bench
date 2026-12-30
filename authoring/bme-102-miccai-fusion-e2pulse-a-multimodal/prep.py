from pathlib import Path
import re
src = Path('upstream-repo/train_utils/model_handler.py').read_text().split('class Discriminator')[0]
src = src.replace('import config as cfg\n','').replace('from torch.nn.utils import spectral_norm\n','')
src = re.sub(r'\b(64|128|256|512)\b',lambda m:str(int(m[0])//8),src)
Path('model_handler.py').write_text(src.rstrip()+'\n')
