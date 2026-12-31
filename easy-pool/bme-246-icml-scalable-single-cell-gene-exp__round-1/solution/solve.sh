#!/bin/sh
set -eu
base=$(cd "$(dirname "$0")" && pwd)
cd /workspace
sed -i '/^    def reconstruct(/,$d' nnets.py
cat >> nnets.py <<'PY'
    def reconstruct(self, head, latent, genes, assay):
        from panel import profiles
        from inverse import estimate
        order = genes.argsort()
        p, theta = profiles(self, head, latent, genes[order])
        weights, fractions = estimate(p.numpy(), theta[0].numpy(),
            assay['counts'][:, order].numpy(), assay['depth'].numpy(),
            assay['ambient'][order].numpy(), assay['paths'].numpy(),
            assay['spike'][order].numpy(), assay["exposure"],
            assay["pairs"].numpy(), assay["band"][order].numpy(), assay["tags"].numpy())
        return torch.from_numpy(weights), torch.from_numpy(fractions)
PY
cp "$base/inverse.py" .
