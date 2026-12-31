### Additional coverage

The two historical cohorts test a different distribution, including abrupt shifts and faster raised-cosine movements. They use the archived grader and original ceilings. Their reported rewards apply only to those regression tests. The public grading results above use the blind verifier and the revised ceilings.

| Historical suite | Reward | Pooled | Worst regime | Seconds | Peak MiB |
|---|---:|---|---|---:|---:|
| 312692 | 1.0 | 0.05248166 0.02856814 0.06135159 0.06300688 0.01877412 | 0.06818419 0.03936415 0.0747834  0.08095475 0.02094194 | 64 | 288.9 |
| 1003361550 | 1.0 | 0.05349353 0.02876132 0.06270145 0.06218182 0.02019266 | 0.06446343 0.03376574 0.07332915 0.07347736 0.02354188 | 73 | 280.3 |

Supplementary episodes exercise independent source counts, fine plateaus at 0.10 and 0.25, and live durations of 300, 425, 800 and 1,000 ticks. Each calibration uses 300–1,000 ticks. The two-source variant retains only the first two spatial fields. The four-source variant introduces a separate, shifted dipole with reversed column polarity. These are diagnostic runs outside the 27 checks. All drives and poses satisfy the same actuation tests. Each group of four meets the per-regime limits.

| Physical sources per digit | Detected per digit | Scores |
|---|---|---|
| 2 | 2 | 0.028312 / 0.020003 / 0.058437 / 0.061101 / 0.012924 |
| 4 | 4 | 0.020564 / 0.015947 / 0.041059 / 0.045808 / 0.010544 |

## Reproduction and handoff

Build the environment as bmebench-a-bme-311-scienceadvan-myogestic-emg-interfa:dev. From the private task directory use repair/run.sh with the candidate directory name (or oracle), absolute test directory and a new output label. The task tests and repair/holdout provide the repeated suites. The original verifier is in repair/original and the runner mounts its corresponding contract read-only for that regression. The other supplementary tests are in repair/legacy-dev, fresh and repair/edge. Full precision outputs, smoke results and cgroup peaks are in repair/outputs. The solution, test and contract hashes are in repair/freeze.sha256. All public hashes are in PUBLIC-HANDOFF.md.

All reported runs used Docker directly. The historical reviewer’s Harbor verdict predates the repair. Independent acceptance remains with Role B.
