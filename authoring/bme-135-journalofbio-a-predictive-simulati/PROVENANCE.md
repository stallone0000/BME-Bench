# Private Stage 0 assessment

Bryce A Killen, Gil Serrancoli, Lars D’Hondt, Miel Willems, Friedl De Groote, Ilse Jonkers. “A predictive simulation framework for personalised in silico gait retraining in knee osteoarthritis.” Journal of Biomechanics 205 (2026), 113409. DOI 10.1016/j.jbiomech.2026.113409. Published online 12 June 2026.

- Paper https://lirias.kuleuven.be/retrieve/6b57a061-f949-4562-8355-ae33338b754d
- Repository https://github.com/kuleuvenneuromechanics/predsim
- Verified HEAD `68e22b9494220623cadcdc7006c2c2eb0483ead0`
- Local evidence includes the complete six-page text in `paper.txt`, the PDF and the read-only `upstream-repo` symlink. Line references below use this checkout.

## Paper and implementation crosswalk

The paper describes its operators in prose, with two enumerated terms in §2.2 and no numbered equations or algorithm listings. The checkout contains the parent predictive simulation framework. The following distinguishes implemented components from the reported extensions.

| Paper location and operator | Pinned source and coverage |
| --- | --- |
| §2.1, Fig. 1. Bilateral medial and lateral contact bodies, femoral weld, six-degree-of-freedom tibiofemoral articulation and ligaments | `main.m` selects `Subjects/Falisse_et_al_2022/Falisse_et_al_2022.osim`. Its body set has femora and tibiae without the two added contact bodies per knee. `PreProcessing/get_ligament_info.m`, `CasadiFunctions/createCasadi_Ligaments.m` and `OCP/OCP_formulation.m:486–516` support generic ligament moments. No corresponding adapted knee model identified among the five supplied .osim files. |
| §2.2 item 1, §3.1, Fig. 2. Vertical inverse dynamics loads corrected for muscle contributions at each compartment, independently weighted in the objective | `OCP/OCP_formulation.m:52–67,447–516,779–810` loads the external dynamics function, accumulates costs, evaluates moment balance and minimizes the scaled objective. Its cost breakdown at lines 1098–1162 lacks these two load penalties. S001 used equal compartment weights 5 and 10 versus reference. Reported second-peak reduction was about 500–700 N, mainly medial. |
| §2.2 item 2, §3.2, Figs. 3–4. Normalized RMS tracking of measured sagittal hip, knee and ankle kinematics, weights 10 and 20 for S001 and S204 | `OCP/IK_Guess_Full_GC.mot` supplies an initial guess via `main.m`. `OCP/OCP_formulation.m:586–591` and `CasadiFunctions/createCasadi_TrackSynW.m` track synergy weights. Neither implements the paper's measured joint-angle objective. |
| §§2.3, 3.3, Table 1, Fig. 5. Subject scaling and gait speed for reference, then imaging-derived alignment sensitivity without tracking for S207, 2.5° external rotation and 1.7° adduction | `run_pred_sim.m:126–153` passes the model through preprocessing, function construction and optimal control. `PreProcessing/get_model_info.m:81–82` loads the OpenSim model. No S001, S204 or S207 model set identified in `Subjects/`. |
| §4. Proof of concept and limits | No validated therapeutic unloading threshold or demonstrated in vivo adoption. Reported changes are simulation outcomes. The authors report about 12 hours per simulation on a high-performance workstation (`paper.txt:330–333`). |

## Gate decision

Skip at Stage 0. The documented execution path requires proprietary MATLAB and two required toolboxes (`README.md:39`), OpenSim's MATLAB API and CasADi. `PreProcessing/PreProcessing.m:54` calls `osim2dll`. Its Unix branch at `PreProcessing/osim2dll.m:175–176` references `opensimAD_linux/utilities`. Git reports uninitialized gitlinks for both generators, including Linux commit `123daf3ed85f16e8337a6dc68cab6cdd279b04b5`. No generated .so is present. The sole C file `LinearAlgebra/mldivide_lapack.c:20–23` is a MATLAB MEX helper and the Python file `Documentation/source/conf.py` configures Sphinx.

The upstream example estimate of 40 minutes (`README.md:62`) and the paper's adapted run time both exceed the 120-second verifier budget. These are source estimates, not local timings. The supplied checkout has no runnable offline ARM64 implementation of the adapted solver. No container build, task files or control trials were undertaken.
