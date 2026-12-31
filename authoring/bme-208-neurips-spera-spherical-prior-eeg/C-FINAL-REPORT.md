# Role C Final Gate Adjudication Report — `bme-208-neurips-spera-spherical-prior-eeg` (Round 2)

- **Decision**: **`needs_b_repair`** (Difficulty gate **INVALID** — false-negative verifier bug in `tests/run_verify.py`)
- **Task**: `/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg` (`T01_BSP`, `neuro-signal`, `gpu_required: false`)
- **Trial Inspected**: `/data/shared/benchmarks/bme-bench/synth/harbor-jobs/bme-sol-bme-208-neurips-spera-sp-r2-a1-1798702007/bme-208-neurips-spera-spherical__EVw9oMy` (`openai/gpt-6.2-sol`, `medium`, Round 2)
- **Harbor Execution Integrity**: Valid container execution (`exception_info: null`, `rate_limited: false`, `41` turns, `30` command executions, `4,883` reasoning output tokens, `514.07s` elapsed, verifier `98.78s`, peak RSS `703.21 MiB`).

---

## 1. Root Cause of `reward = 0.0` — False-Negative Verifier Bug (Role B)

In `bme-208-neurips-spera-spherical__EVw9oMy`, `gpt-6.2-sol medium` did **not** fail due to biomedical engineering, signal processing, or algorithmic complexity. It failed **solely** due to an unfair PyTorch hook trap in `tests/run_verify.py`:

1. **What `environment/CONTRACT.md` (line 13) instructs**:
   > `kernel.lead_field(xyz, poles)` returns a NumPy float64 G of shape [C,K]. **Call the installed instance's forward method** and use its response on each invocation.
2. **What `gpt-6.2-sol medium` implemented in `eeg/spatial.py`** (`agent/codex.txt`, `item_8`):
   ```python
   with torch.no_grad():
       block = self.forward(coords.unsqueeze(0))[0, :len(xyz), len(xyz):]
   ```
   This **literally** invokes `PairwiseLegendreBias.forward` on the installed instance with zero bypass, uses its output directly, and passes every numerical calibration check (pure degrees 1/4/7/8, mixed min/max dims, non-unit vectors, and `scale = -1.0` sign reversal within `2e-5`).
3. **Why `tests/run_verify.py` falsely rejected it** (lines 264–272 in `_run_lead_field_calibration`, lines 344–357 in `_execute_recording`):
   ```python
   handle = kernel.register_forward_hook(_hook)
   ```
   In PyTorch `torch.nn.Module`, `register_forward_hook` only triggers when calling `kernel(...)` (`Module.__call__`), and **never fires** on direct `self.forward(...)` calls. Consequently, `calls[0]` remained `0` on every call, triggering all 10 failed cases out of 54:
   - `lead_field_calibration` (`0/8`): every probe failed solely with `"forward() was NOT called on installed PairwiseLegendreBias"` (zero numerical errors).
   - `integrity_and_antibypass::antibypass_forward_hook`: `"bypass detected: forward() not invoked"`.
   - `boundary_and_invariants::extreme_min_dims_two_token`: `"gate 0: lead_field bypassed forward()"`.

---

## 2. Solver Performance on All Biomedical / Physics / Scoring Checks (44/54 Passed; 30/30 Continuous Axes Beat Oracle)

`gpt-6.2-sol medium` implemented a complete causal 3-route IMM + sequential truncated-normal (censoring) moment-matching + boundary-transport ensemble filter (`eeg/recovery.py`, Numba-accelerated) and **beat Role A's oracle on all 30/30 population/axis metrics**:

| Population | Voltage (Solver / Oracle / Ceil / HR) | Latent (Solver / Oracle / Ceil / HR) | Relation (Solver / Oracle / Ceil / HR) | Power (Solver / Oracle / Ceil / HR) | Clock (Solver / Oracle / Ceil / HR) | Contact (Solver / Oracle / Ceil / HR) |
|---|---:|---:|---:|---:|---:|---:|
| `mobile` | `0.546` / `0.566` / `0.790` (**+30.9%**) | `0.375` / `0.386` / `0.476` (**+21.2%**) | `0.186` / `0.194` / `0.249` (**+25.3%**) | `0.606` / `0.652` / `0.814` (**+25.6%**) | `0.302` / `0.308` / `0.500` (**+39.5%**) | `0.514` / `0.545` / `0.695` (**+26.1%**) |
| `frontal` | `0.634` / `0.650` / `0.926` (**+31.5%**) | `0.397` / `0.406` / `0.543` (**+27.0%**) | `0.180` / `0.187` / `0.239` (**+24.7%**) | `0.651` / `0.709` / `0.893` (**+27.1%**) | `0.359` / `0.366` / `0.640` (**+43.9%**) | `0.568` / `0.583` / `0.815` (**+30.3%**) |
| `sparse` | `0.537` / `0.555` / `0.766` (**+29.9%**) | `0.368` / `0.381` / `0.480` (**+23.4%**) | `0.183` / `0.193` / `0.242` (**+24.5%**) | `0.592` / `0.634` / `0.801` (**+26.1%**) | `0.273` / `0.276` / `0.518` (**+47.3%**) | `0.445` / `0.464` / `0.643` (**+30.9%**) |
| `traction` | `0.546` / `0.597` / `0.805` (**+32.2%**) | `0.326` / `0.359` / `0.490` (**+33.4%**) | `0.189` / `0.197` / `0.243` (**+22.1%**) | `0.594` / `0.653` / `0.823` (**+27.8%**) | `0.203` / `0.264` / `0.529` (**+61.6%**) | `0.468` / `0.585` / `0.772` (**+39.3%**) |
| `pooled` | `0.566` / `0.592` / `0.822` (**+31.2%**) | `0.366` / `0.383` / `0.499` (**+26.6%**) | `0.184` / `0.193` / `0.243` (**+24.1%**) | `0.611` / `0.662` / `0.833` (**+26.7%**) | `0.290` / `0.306` / `0.544` (**+46.7%**) | `0.501` / `0.546` / `0.733` (**+31.6%**) |

All 3 causality/replay checks passed (`0.00e+00` diff), all 192 scored-pool hard invariants passed, 4/4 non-hook boundary probes passed, frozen instrument immutability passed, and memory (`703.2 MiB <= 3072 MiB`) and runtime (`98.78s <= 580s`) passed cleanly.

---

## 3. Paper Grounding, Official Repo & Day-1 Anonymity Gate (PASS)

- `paper.txt`: `169,322` chars (`>= 14,000` required) — PASS.
- `paper.pdf`: valid `PDF document, version 1.7` (NeurIPS 2026) — PASS.
- `upstream-repo/`: git HEAD `8fcefeda3d5021148376ac82599f6219a6f5f732` verified — PASS.
- `PROVENANCE.md`: exact NeurIPS 2026 venue + Paper Sections/Equations ↔ Upstream Repo Files mapping — PASS.
- Anonymity & provenance leak scan over `tasks/bme-208-neurips-spera-spherical-prior-eeg/`: **0 matches** (`CLEAN`) — PASS.

---

## 4. Required Remediation

1. **Role B (`needs_b_repair`)**: Update `tests/run_verify.py` lines 264–272 and 344–357 so `forward()` invocation tracking intercepts **both** `self(...)` and direct `self.forward(...)` calls (e.g., wrapping `kernel.forward` on the instance or `PairwiseLegendreBias.forward` inside a `try/finally` block) while continuing to catch standalone bypasses (`ctrl2_standalone_bypass`, where neither is called). Re-run Role B controls and native Harbor `oracle`/`nop` verification.
2. **Difficulty Re-Gate & Likely Hardening**: After Role B fixes the verifier, re-run `sol62_medium_x1`. Because `gpt-6.2-sol medium` cleared all 30/30 quantitative axes with `+21.17%` to `+61.60%` headroom (outperforming the oracle on every axis), it is expected to solve `1/1` on Round 2's current difficulty, which will likely require a subsequent Role A hardening round.
