# Private Stage 0 review

Mohamed Aziz Boukraa, Yücel Karabiyik, Andreas Austeng, Sverre Holm and Sven Peter Näsholm (2026). “Proof of concept for full-waveform inversion in ultrasound time-harmonic shear-wave elastography.” *Physics in Medicine & Biology* **71**(10), 105011. Published 26 May 2026. [DOI 10.1088/1361-6560/ae6af4](https://doi.org/10.1088/1361-6560/ae6af4). [Paper](https://iopscience.iop.org/article/10.1088/1361-6560/ae6af4/pdf). Data availability statement and reference Boukraa (2026) point to [Zenodo 18979433](https://doi.org/10.5281/zenodo.18979433).

[Official dataset repository](https://github.com/med-aziz-boukraa/data-fwi-sw-elasto-paper), verified HEAD `41b42df25969a0aaa68f24941b1f81c1dd322f21`. Local links are `paper.pdf`, `paper.txt` and `upstream-repo`.

## Paper to repository mapping

| Paper | Evidence in the pinned tree |
| --- | --- |
| §§2.1.1–2.1.2, Eqs. 1–13, Table 1 | Scalar axial displacement in isotropic, nearly incompressible tissue with constant density, fractional Kelvin–Voigt modulus and dispersive speed. A harmonic line traction spans the central 80% of the source edge. Other edges use absorption. README describes the simulated data. No P2 FreeFEM assembly, PML or linear solver source is present. |
| §2.1.3, Eqs. 14–15, Fig. 3 and §3.1, Figs. 7–10 | Depth-dependent additive and multiplicative noise before Fourier analysis. `ReadDataCircularInclusion.m` lines 31–102 select a noise level and frequency, read precomputed complex fields from `Dataset-Circular-Inclusion.h5`, interpolate and display. No noise generator or reconstruction comparison code. |
| §§2.2.1–2.2.4, Eqs. 16–24, Algorithm 1, Fig. 4 and Appendix Table A1 | The inversion fits the real modulus with fixed loss using normalized cross-correlation, adjoint gradients and L-BFGS with a Wolfe line search. No implementation of the objective, adjoint or optimization loop. The readers use `utils/ffmatlib/{convert_pde_data,prepare_mesh,fftri2grid}.m` for display resampling. The four C files are triangle/tetrahedron grid interpolation MEX variants. They do not implement the forward or adjoint system. |
| §§2.2.5, 3.2, Fig. 11 | `ReadMultipleHighNoise.m` lines 30–93 read one of 11 realizations at 150 Hz from `Dataset-Circular-Inclusion-MultiHighNoise.h5`. The circular inclusion reader also accesses high-noise fields from 100 to 200 Hz. No multishot or collective optimization. |
| §3.2, Fig. 12 and Table 3 | `ReadData3Circles.m` lines 9–90 and `ReadDataLargePhantom.m` lines 32–131 load `Dataset-3Circles.h5` and `Dataset-LargerPhantom-NoNoise.h5`. They read stored shear speed alongside displacement. Neither performs sequential or collective inversion or computes bias, SD or SSIM. |
| §§4–5 | Synthetic proof of concept only. The authors discuss cycle skipping, uncertain boundaries and fixed viscosity. In vivo validation is future work. No clinical safety limits are specified. |

## Gate decision

**SKIP_NON_FIT** under the missing-core-source criterion. The complete tracked tree contains only dataset readers at the root alongside data and documentation, with utilities confined to `utils/ffmatlib` and `utils/export_fig_folder` plus metadata. The README explicitly describes reading and visualization. Reconstructing the paper's solver from scratch would leave no upstream inversion engine to extend. No task or Docker artifacts were created.
