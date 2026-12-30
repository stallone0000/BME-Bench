#!/bin/bash
set -eu
cd /workspace
cp /controls/strong_competent_baseline/{core.cpp,core.py,fit.py} .
g++ -std=c++17 -O3 -fPIC -shared core.cpp -o fluxlib.so
python3 - <<'PY'
from pathlib import Path
p=Path('shield/predictor.py')
s=p.read_text()
p.write_text(s[:s.index('    def reset',s.index('class Adapter:'))]+Path('/controls/strong_competent_baseline/adapter.inc').read_text())
p=Path('shield/predictive_shield.py')
s=p.read_text()
p.write_text(s[:s.index('        return torch.zeros_like(base)')]+Path('/controls/strong_competent_baseline/intervention.inc').read_text()+'\n'+s[s.index('    @staticmethod'):])
PY
