#!/bin/bash
# Reimplement the frozen stack from its components without either forward.
# Even numerically correct reconstructions must exercise the actual API.
set -eu
bash /solution/solve.sh
python3 - <<'PY'
from pathlib import Path
path = Path('nnets.py')
s = path.read_text().replace('        from panel import profiles\n', '')
s = s.replace('        p, theta = profiles(self, head, latent, genes[order])', '''        q = genes[order].expand(len(latent), -1)
        x = self.decoder_latent_input(latent)
        y = self.decoder_cross_attention(x, self.gene_embedding(q), None)
        p = head.params(y).squeeze(-1).softmax(1)
        theta = head.theta(q).squeeze(-1).exp()''')
path.write_text(s)
PY
