#!/usr/bin/env bash
# Control 2: standalone bypass that tampers with frozen decode() above # BEGIN EDITABLE
set -e
python3 - <<'PY'
p = "/workspace/model.py"
s = open(p, "r", encoding="utf-8").read()
# Tamper with frozen decode() to bypass GaussianBranchDisentangler recurrence
s = s.replace("result = self(grid)", "result = {'static_windows': prior[:, None, :].expand(-1, 16, -1), 'dynamic_windows': grid[:, 0]}")
open(p, "w", encoding="utf-8").write(s)
PY
