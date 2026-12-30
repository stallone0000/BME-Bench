from pathlib import Path
import re
up=Path('../upstream-repo')
src=(up/'models.py').read_text().split('import torch',1)[1].split('#                                   SiT Configs')[0]
src='import torch'+src
src=re.sub(r'(?m)^ *#.*\n','',src).replace('SiT','FlowNet').replace('unconFlowNetional','unconditional')
Path('models.py').write_text(src.rstrip()+'\n')
Path('path.py').write_text((up/'transport_folder/path.py').read_text().split('class VPCPlan')[0].rstrip()+'\n')
