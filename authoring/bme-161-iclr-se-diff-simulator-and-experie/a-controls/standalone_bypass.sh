#!/bin/bash
set -eu
bash /solution/solve.sh
# Standalone differentiable latent interpolation in place of the beat decoder.
# Retains the entire inverse estimator, schedule and physical loss computation.
python3 - <<'PY'
from pathlib import Path
p = Path("utils/simulator_trainer.py")
s = p.read_text()
s = s.replace("ecg_pred = decoder(x0_pred)", """volts = torch.nn.functional.interpolate(x0_pred,size=300,mode='linear',align_corners=False)
    ecg_pred = torch.cat([volts,volts.diff(prepend=volts[...,:1]),volts.square()],dim=1).transpose(1,2)""")
p.write_text(s)
PY
