# Private Stage 0 record

Juntong Lai and Damien Lacroix (2026). A novel integrative multi-scale framework of inflammation and mechanical loading in knee osteoarthritis. *Biomechanics and Modeling in Mechanobiology* 25(3), article 55. Published 3 June 2026. [DOI](https://doi.org/10.1007/s10237-026-02072-8) · [Published PDF](https://eprints.whiterose.ac.uk/id/eprint/243005/1/s10237-026-02072-8.pdf).

The paper's Data Availability statement identifies [the upstream repository](https://github.com/juntonglai/mcd-oa). Verified HEAD `f330fecb75275a81ef6175b76e033e88760a981f` against the seed. The local links `paper.pdf`, `paper.txt` and `upstream-repo` point to the prefetched sources.

## Paper and implementation

| Paper | Upstream files and role |
| --- | --- |
| §2.1, Table 1 | The 0.1 s heel-strike consolidation problem uses 73,124 C3D10 and 107,446 C3D10MP elements with sliding contact and poroelastic cartilage. `MasterRun.m` lines 74–80, 177–227, 239–253 stage the deck, launch Abaqus and request field extraction. `Lib_pyCodes/abaqusReadODB.py` lines 7–17, 40–44, 63–67 read maximum principal stresses. The subject-specific FE model itself is absent. |
| §2.2, Eqs. (1)–(2) | `Lib_Algorithms/MDLAlogri.m` thresholds normalized stress excess at zero and accumulates it without healing. `Lib_Algorithms/CalculateArsDamage.m` raises the accumulated sum to the damage exponent before mediator integration. |
| §2.2, Eqs. (3)–(7) | `Gen_initialCon_infla.m` prepares initial concentrations. `Lib_mCodes/Initiation.m` and `Lib_mCodes/ODEsOfInflammation.m` parameterize and evolve pro- and anti-inflammatory cytokines, MMPs, adipokines and fibronectin fragments. `Lib_Algorithms/IDLAlgori.m` uses parallel element-wise ode15s with damage forcing and carries concentrations forward. |
| §2.2, Eqs. (8)–(9), §2.3, Fig. 1 | `Lib_Algorithms/MechanoBioAlgori.m` lines 34–55 preserves undamaged material and bounds damaged modulus below by 1% of baseline and permeability above by four times baseline at paper settings. `Lib_pyCodes/UpdateINP.py` and `MasterRun.m` lines 177–186 feed these properties into the next solve. |
| §§2.4, 3.1–3.3, Table 2, Figs. 2–8 | `GenArgumentMat.m` exposes BMI, stress threshold, exponent and fragment cap. `MasterRun.m` lines 274, 299, 310 chain the operators. The paper distinguishes a single-iteration synthetic stress sweep (0–10 MPa) from 60 monthly updates at BMI 18, 25 and 36 with 500, 674 and 1000 N loads and thresholds 0.1–0.5 MPa. Outcomes include volume with integrity above 75%, degeneration distributions and damage per 1% degeneration. Section 4 limits interpretation to qualitative validation under a simplified load. |

## Gate decision

Skipped under the proprietary execution dependency criterion. The pinned Git tree contains no .inp or .odb file. README.md lines 74–86 and 131–138 document the omitted input, external Abaqus license and MATLAB toolbox requirement. The only FE execution path runs an Abaqus job and extracts its ODB through Abaqus Python. A synthetic stress sweep could exercise the local response equations alone. It would omit the feedback from evolving material properties into the next contact solve. The repository supplies no alternative solver for that step. No runtime or memory results are claimed.
