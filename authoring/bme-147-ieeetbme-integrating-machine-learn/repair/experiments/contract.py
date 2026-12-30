from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text()
i=s.index('| `treadmill_speed_mps`')
j=s.index('\n\n',i)
s=s[:i]+'''| `treadmill_speed_mps` | `float` | No | Norm of the vector below | Nonnegative speed magnitude in m/s, for information only. |
| `treadmill_belt_velocity_xz` | `[float, float]` | **Required whenever `gait_style == "treadmill"`** | `[0, 0]` for overground | Authoritative horizontal velocity correction in world X,Z order (m/s). Use these two signed components unchanged for `v_belt_xz`. |

The vector is the **negative** of the physical belt velocity. For a backward-moving belt at speed v along the walking axis, it is `[v cos(ψ), -v sin(ψ)]`. Relative foot velocity equals world foot velocity plus `[v_bx, 0, v_bz]`. The vector takes precedence over the rounded scalar speed and any estimated pelvis heading. Overground trials have zero correction.''' +s[j:]
s=s.replace('- Marker Y-coordinates','- Suffixes may vary by marker. If multiple versions of one landmark are present, the priority is `_study_offsetRemoved`, then `_study`, then the base name. Column order carries no anatomical meaning.\n- Marker Y-coordinates')
s=s.replace('## 3. Coordinate', '''### 2.5 Time alignment and boundaries

All timestamps are seconds on the same clock. Each input table is in strictly increasing time order. Use its explicit time column, including any nonzero start time. Frame numbers and nominal rates do not define time. There is no camera or force-channel lag to apply. Each trial is independent. Full-trial, offline processing is allowed, including samples on either side of a mesh node. There is no prescribed estimator, filter, internal padding or history initialization.

Output index k runs from 0 through N inclusive, with both endpoints scored where the masks allow. The two auxiliary arrays use all original rows of their respective tables in file order. No padding, cropping, time shifts, phase alignment, endpoint duplication or resampling is applied by the scorer. Metrics compare equal node indices directly. A threshold written with `>` or `<` excludes equality.

---

## 3. Coordinate''').replace('---\n\n### 2.5','### 2.5')
s=s.replace('Residual rotational moments `[Mx, My, Mz]` on pelvis','Generalized residual moments in pelvis tilt, list, rotation order').replace('Time-varying vertical offset trajectory estimated','Signed correction added to world Y, estimated').replace('Anterior-posterior COP trajectory predicted by Stage-2 `MLP_AR` for `eval_leg` (finite 1D array on the `.mot` GRF timeline).','Stage-2 `MLP_AR` COP for `eval_leg` projected on the estimated forward axis from the lab origin, with belt displacement removed. Only finiteness and schema are scored for the two auxiliary traces, including swing samples.')
s=s.replace('   - Mean 2D Euclidean COP discrepancy','   - Mean 2D Euclidean COP discrepancy pooled over both feet (one sample per active foot and node, zero if empty)').replace('   On strictly interior swing frames of `eval_leg`','   On strictly interior swing frames of `eval_leg`').replace('mean predicted vertical GRF', 'mean physical vertical GRF').replace('7. **Determinism**','   A node qualifies only if all existing nodes from k−2 through k+2 inclusive meet the strict swing test. Clip this window at trial boundaries. The empty-mask mean is zero.\n7. **Determinism**')
s=s.replace('falling back to interior stance indices if empty','if empty, use stance excluding its first and last nodes, or all stance if there are at most two stance nodes')
s=s.replace('### 6.2 Dual-Lock', '''The force components are scored in world axes. KAM is the signed value in row 3 of the moment array (zero-based). For each peak, take the largest signed sample separately in each trace on the same true stance mask. Tied maxima have equal value and no time penalty. No interpolation is used for a peak. Equilibrium RMS is the square root of the mean squared component over all six rows and all true stance nodes. All hidden trials have nonempty stance.

### 6.2 Dual-Lock''')
s=s.replace('| Competing Axis |', '''Each pooled value is the arithmetic mean of the 16 trial metrics with equal trial weights, rounded once with Python `round(float(mean), 5)` before comparison. Per-regime checks use unrounded values. Equality passes every ceiling.

| Competing Axis |''')
s=s.replace('Total verifier timeout is `600 s` across the entire hidden evaluation suite; target runtime is $\\le 15\\,\\text{s}$ per trial ($\\le 180\\,\\text{s}$ for a 16-regime suite).','The verifier has `900 s` total, including a separate CLI repeat with a `120 s` timeout. The CLI and Python API must write matching archives. The API must also return the arrays as a dictionary.')
s=s.replace('Strictly $\\le 3.0\\,\\text{GiB}$ RSS.', 'Strictly $\\le 3.0\\,\\text{GiB}$ RSS. The verifier compares the larger peak RSS of its process and its children to this bound.')
# Protect math delimiters in Markdown tables.
lines=s.splitlines()
for i,line in enumerate(lines):
 if line.startswith('| `') and 'sum_' in line:
  cells=line.split(' | ')
  cells[1]=cells[1].replace(r'\|',r'\Vert ').replace('|',r'\vert ')
  lines[i]=' | '.join(cells)
p.write_text('\n'.join(lines)+'\n')
