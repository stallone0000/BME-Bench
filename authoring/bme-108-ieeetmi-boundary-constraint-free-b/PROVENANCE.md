# Source record (private)

Zixin Yang, Richard Simon, Kelly Merrell and Cristian A. Linte. “Boundary Constraint-Free Biomechanical Model-Based Surface Matching for Intraoperative Liver Deformation Correction.” IEEE Transactions on Medical Imaging (IEEE TMI), 2025. DOI 10.1109/TMI.2024.3515632. Full text read from paper.txt (arXiv:2403.09964v4, 17 Mar 2025, https://arxiv.org/pdf/2403.09964.pdf). The seed uses the journal publication year. The repository README cites 2024.
Official source https://github.com/zixinyang9109/bcf-fem, HEAD a1292889a5e60d22a20ea167c14b4fb212f69b69 checked by git rev-parse. The three local links point into the prefetched tree. No upstream edits. No license file or attribution headers found in the selected code.

| Paper | Commit paths and functions | Use |
|---|---|---|
| II A–B, (1)–(2), IV implementation | BCF-FEM/include/{Common,FEM3DD}.h, BCF-FEM/src/FEM3DD.cpp setup, calculateStiffnessMatrix, CalculateElementMatrix_Tetrahedron, LinearElastic, compute_BN_matrix | Actual linearized tetrahedral assembly including engineering shear, Lamé parameters and sparse triplet scatter. Removed dead demo code and Windows paths, promoted mesh precision. |
| III D (13), Algorithm 1 lines 1–5 | BCF-FEM/src/ForceDrivenRegistration.cpp setup L93–142, SetInitialConditions L605–676, include/ForceDrivenRegistration.h m_solver, src/run_registration.cpp L91–170,305–341 | Use all surface vertices as force vertices with no prescribed supports. Source applies springs only there, although text describes all nodes. Retain code convention and source SimplicialLDLT (paper mentions LLT). |
| III A–B (3)–(6), Fig. 1 | same registration source, gradientDataTerm L821–896, ClosestPoint L1117–1284, ClosestPointMP L1287 ff | Serial triangle kernel retained with double precision and a bounding box rejection. Store live barycentric associations and residuals for multiple load states. |
| III C (7)–(12), Algorithm 1 lines 6–12 | same source solve L730–817, gradientDataTerm and updateAlpha L899–941 | Replace single-frame optimization and step choice with editable multi-load inverse force model and coupled updates. Reference uses the same compliance in data space, lagged projection and projected force derivatives with robust reduced normal equations in place of scalar acceleration. |
| I, IV (14), V A–E Tables I–V, VI B–C | BCF-FEM/app/run_{our_phantom,pbsm_dataset,sparse_dataset}.cpp, Evaluation/eva_our_dataset.py cal_error / eva_off_txt, Evaluation/eva_sparse_dataset.py | In silico partial liver scans, load variation, coverage, alignment and contamination stress. Euclidean TRE at embedded targets via exact element interpolation instead of four-neighbour approximation. Paper's sub-5 mm mean goal informs evaluation. |

The phase-dependent pair of loading fields, dominant load directions, virtual acquisition protocol, additional field and element metrics, and numerical safety limits are benchmark extensions. No patient data, no attempt to infer true applied forces, and no clinical validation. The finite element and triangle kernels run inside the registration loop on every phantom.

## Projection correction

For Section III B, Eq. (6), the serial ClosestPoint branch inherited from BCF-FEM/src/ForceDrivenRegistration.cpp used the second edge's coefficients when setting the first edge coordinate with t fixed at zero. The vendored src/Projection.cpp now uses the clamped projection onto v1 − v0 in this region. The pinned upstream tree is unchanged.

## Repair after independent evaluation

Sections IV and V D motivate the partial visibility, initial alignment errors and noise in tests/phantom.py. Section VI C discusses limited sampling. The 12 simulated volumes span six families with persistent gaps, opposed loads, clustered clutter, near-incompressibility, a sparse view and unequal noise. They retain the original view and contact locations. The revised force directions include variable transverse components and the elastic motion amplitudes are larger. These values are simulation design choices.

The modified solution/ForceModel.cpp separates resultant and moment in nodal force space and uses correlated vector-valued load modes before applying the Section III D compliance. The simultaneous two-column robust update in solution/ForceDrivenRegistration.cpp uses the Section III B correspondence operator on every iteration. Neither the paper nor the upstream repository specifies this prior or multi-state extension. The fixed FEM and corrected projection kernels are unchanged in this repair. tests/grade.py enforces the same per-case ceilings in every family in addition to the pooled limits.
