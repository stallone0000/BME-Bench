# Private source record

David Lung, Yuting Jia, Roland Blumer, Lukas Reissig, Lydia M Zopf, Patrick Heimel, Christoph Kraus, Andrea Moro, Matteo Fachino and Max Haberbusch. Golgi: an open-source graphical platform for image-to-recruitment modeling of peripheral nerve stimulation. Journal of Neural Engineering **23** (2026) 066010. Published 10 November 2026. DOI 10.1088/1741-2552/aeba17. https://iopscience.iop.org/article/10.1088/1741-2552/aeba17/pdf

Official repository https://github.com/cellularsyntax/golgi at e973289d3091e0d2f699d9cec7ceb450912abba0 (local git HEAD verified). Full text, PDF and checkout linked here, never copied wholesale. AGPL-3.0-or-later. The original collective notice is “Copyright (C) 2026 the golgi authors.” The blind cut identifies that collective as the upstream authors. Retain this association and restore the original collective name in attributed releases.

| Paper | Pinned source | Scope |
|---|---|---|
| §2.2–2.3, table 1, eqs. 1–3, Fig 3A–C | golgi/compute/solve_nerve_ci.py, _sigma_tensor and run_ci_solve (a00 through a10, g=1/Rs, grounded boundary and contact RHS), golgi/conductivity/materials.py | background for the lead bank interface, no mesher or volume solve required |
| §2.3 eq. 4, §§3.1,3.3 Fig 4A | golgi/compute/solve_nerve_ci.py, _write_fiber_h5 and paths_Ve.npz output, paper_figs/validate_fiber.py point_source_Ve_mV | superposed sampled columns and reduced analytic monopole calibration phantom, with finite contact core, axial stretch and displaced source positions |
| §§2.4–2.5, Fig 3D and S17 | paper_figs/fig5_thresholds.py _taper, _worker and paper_figs/new_human_steer_opt.py load_af, peak_af | extracted taper, cumulative 3D arclength, Gaussian smoothing, nested spatial gradients, superposition and segmented depolarizing maximum. Keep physical scale, limit initiation to central nodes. Use the steering proxy, not NEURON spike detection. |
| §§3.3–3.6, S8, Figs 5–8 | paper_figs/validate_fiber.py strength-duration sweep, paper_figs/new_human_tripole_sweep_build.py build_one, golgi/pipeline/selectivity.py branch_ids_present, compute_branch_recruitment, _coalesce_offtarget_recruitment, compute_veraart_si | 4 by 5 cuff indexing and guarded patterns, diameter-dependent two-parameter threshold surrogate and population scoring. Use implementation's normalized SI rather than steering script's difference. |
| §4.1 | paper_figs/new_human_sweep.py, paper_figs/rabbit_sweep_fem.py | motivation for pose uncertainty. Synthetic inverse study, no claim that its noise, gain or mixing laws are published clinical findings. |

The paper checks monopole, commercial FEM, canine, intrafascicular and five-fascicle data, reports limited small-fiber accuracy and divergent rabbit versus human selectivity, and warns of terminal artifacts and sensitivity to anatomy. No clinical safety cutoff is inferred. This benchmark uses curved synthetic paths with known destination, current-balanced probes and positive bounded latent parameters. Neither published samples nor private datasets, device programming, proprietary solvers, segmentation weights or GPU backends enter verification.

## Round 1 extension

The same pinned taper, spatial derivatives, peak operator, branch curves and normalized selectivity remain in the execution path or scoring definition. The blockwise sorter refresh, conduction-speed template pools, differential interference model, current-monitor ratios and log-current ramp losses are new synthetic benchmark mechanisms. They are not measurements from the paper. The two-stage physical interface and forward initiation surrogate are unchanged. The current monitor reads delivery mismatch during calibration. The test responses model ideal delivery.
