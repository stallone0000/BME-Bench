from pathlib import Path
u = Path(__file__).parent / 'upstream-repo'
def take(f,*blocks):
    lines=(u/f).read_text().splitlines()
    return '\n'.join(l.rstrip() for i,j in blocks for l in lines[i-1:j])+'\n'
Path('prf.py').write_text('import numpy as np\n\n'+take('nbs/viz_prf.py',(11,29)))
Path('base_encoders.py').write_text('import torch\nimport torch.nn as nn\n\n'+take('base_encoders.py',(17,32))+'''    def __init__(self, h, seq_len=1, n_blocks=1, drop=0.0):
        super().__init__()
'''+take('base_encoders.py',(41,47),(90,124),(128,128)))
f='routers.py'
r=take(f,(1,17))+'''    def subject_maps(self, scan, tuning):
        raise NotImplementedError("subject_maps")

    def forward(self, x):
'''+take(f,(19,24),(29,29))+'''        order = torch.argsort(router_logit, dim=1, descending=True, stable=True)
        topk_indices = order[:, :top_k]
        weights = router_logit.gather(1, topk_indices)
'''+take(f,(31,32),(35,39)).replace(', lb_loss','')
r+='\n\n'+take(f,(138,184)).replace('4096','32')
r+='\n'+take(f,(264,298),(304,315),(337,343),(347,347),(352,355),(395,447),(456,456),(461,463),(466,466),(468,470),(473,473),(479,480)).replace('320','4').replace('456xyz','')
r=r.replace('                granularity_probs, selected_granularity =','        granularity_probs, _ =').replace('                    routed_embeddings, _','                routed_embeddings, _').replace('            final_embeddings = torch.zeros(batch_size, L, D, device=expert_embeddings[0].device)','            final_embeddings = expert_embeddings[0].new_zeros(batch_size, L, D)')
Path('routers.py').write_text(r+'        return final_embeddings\n')
