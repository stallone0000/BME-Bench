#!/bin/bash
set -eu
/solution/solve.sh
sed -i '/^    # Extension point./q' models/var_eeg.py
cat >> models/var_eeg.py <<'PY'
    def render(self, condition):
        from calibration import screen
        y = screen(condition)[:,None]
        return torch.cat([torch.nn.functional.interpolate(
            torch.nn.functional.adaptive_avg_pool2d(y, side), size=8,
            mode="bicubic", align_corners=False) for side in self.patch_nums],1)
PY
