#!/bin/bash
set -eu
sed -i '/# --- editable section ---/q' local/clustering.py
cat >>local/clustering.py <<'PY'
    def _fit_from_original(self, stacked):
        from scipy.ndimage import uniform_filter1d
        self.score = 0.
        return (uniform_filter1d(stacked[:,16:].mean(1),15)>.29).astype(np.uint8)

    def step(self, frame, inhibited):
        self.score = .88*self.score + .12*frame.mean()
        return int(not inhibited and self.score>.29)
PY
