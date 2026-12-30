#!/bin/bash
set -eu
cd /workspace
# Standalone numerical solver. Separate functional encoding, no encoder instance.
sed -i '/^    def encode(/,$d' models/self_attention.py
sed 's/^    //' /solution/encoder >> models/self_attention.py
sed -i '/^    def forward(/,$d; /self.self_attn =/d; s/import SelfAttention/import encode/' models/model.py
cat >>models/model.py <<'PY'
    def forward(self, frame):
        if frame.t == 8:
            features = torch.cat((frame.node_features,frame.positions,
                frame.diffusion_time.unsqueeze(1).expand(-1,frame.node_mask.size(1),-1)),dim=-1)
            self.context = encode(self,features)
        return self.readout(self.context,frame)

PY
cat /solution/readout >>models/model.py
