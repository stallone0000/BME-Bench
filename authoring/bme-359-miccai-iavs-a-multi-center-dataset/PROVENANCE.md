# Stage 0 review

Feiyang Xiao, Yichi Zhang, Xigui Li, Yuanye Zhou, Chen Jiang, Xin Guo, Limei Han, Yuxin Li, Fengping Zhu, and Yuan Cheng. “IAVS: A Multi-Center Dataset and Applicability Evaluation System for Computational Fluid Dynamics-Oriented Intracranial Aneurysm Segmentation.” Medical Image Computing and Computer Assisted Intervention (MICCAI), 2026. [Paper 6086](https://papers.miccai.org/miccai-2026/paper/6086_paper.pdf). No DOI in the seed.

[Official repository](https://github.com/absoluteresonance/iavs) at `acb7e38825e4ba550451bc75733d45fdf2e3c028`. Verified the prefetched checkout's HEAD against the seed. Local links are `paper.pdf`, `paper.txt` and `upstream-repo/`. Reviewed the ten-page text and all seven Python sources.

## Paper to code

| Paper | Released implementation and limits |
| --- | --- |
| §2, Fig. 1, Tables 1–2 | `README.md` and `docs/DATA.md` document the 641 examinations, 587 aneurysms, training/public A/private B split of 467/76/98 and access boundaries. Specialist edits, bifurcation truncation and pressure/velocity residual QC are annotation procedures. |
| §3, Fig. 2, Check Vessel Geometry and Extract Surface Mesh | `cfd_as/check_topology.py` tests Euler number > 0, without separate Betti-number checks. `cfd_as/preprocess_slicer.py::process_case` uses Slicer's 1 mm median, largest island and closed-surface STL export. No explicit separate hole-fill operation. |
| §3, Extract Centerlines and Cut Inlet/Outlet Sections | `cfd_as/extract_centerlines_slicer.py` invokes SlicerVMTK. `cfd_as/cut_stl.py` converts coordinates, matches endpoints, samples arc length and clips with PyVista. The paper specifies one fifth of a terminal segment with proximal fallback below 0.3 mm. The supplied CLI defaults to 0.02 and 0.3 mm. The paper reports manual cutting in about 10% of cases. |
| §3, Enhance Mesh and Fit Surface | `cfd_as/wrap_scripts.py::{doctor,remesh,stl_to_step}` calls licensed Geomagic Wrap for mesh repair, refinement and STEP fitting with 1000 patches. |
| §3, Assign Boundary Conditions | `cfd_as/spaceclaim.py::{match_faces_to_points,label_boundaries}` maps faces to cut origins and uses Ansys SpaceClaim to create wall, fluid, inlet and outlet selections. |
| §3, Generate Mesh, Compute CFD and Hemodynamic Analysis | Fluent polyhedral meshing and steady incompressible Newtonian Navier–Stokes simulation with OpenFOAM icoFoam/PISO at 0.0010–0.0040 kg/s are described in the paper. No corresponding meshing or solver driver is supplied, as confirmed in `cfd_as/README.md` under “What is included”. |
| §3, Eqs. (1)–(3) | `cfd_as/score.py::compute` counts true positives satisfying VTA AND MGA AND BFA and divides by TP + FP + FN. All three flags for true positives are external inputs. `cfd_as/example_cases.csv` illustrates aggregation only. |
| §4, Tables 3–6 | The paper compares localization, cropped segmentation, end-to-end segmentation and applicability on Sets A and B. Best predicted cascades reach 38.33% and 43.05% applicability. The root README lists baseline training/inference as in preparation. Only the final score arithmetic is available in `score.py`. |

## Gate decision

SKIP_NON_FIT. The published conversion and applicability method requires commercial geometry stages and lacks the mesh-generation and blood-flow drivers needed to determine applicability from the geometry. Synthetic vessel inputs could exercise the independent cutter, but cannot supply the missing execution stages. Preassigning their outcomes would reduce the evaluation to aggregation. Stopped before task construction.
