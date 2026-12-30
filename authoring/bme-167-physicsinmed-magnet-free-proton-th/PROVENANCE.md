# Source record

Nair N von Mühlenen, Florentin Bieder, Ye Zhang and Philippe C Cattin (2026). “Magnet-free proton therapy with 4D pencil beam delivery optimisation.” Physics in Medicine & Biology. DOI 10.1088/1361-6560/aeb103. Full text read from linked paper.txt including Supplement A–C, arXiv:2606.03562v1 (2 June 2026), https://arxiv.org/pdf/2606.03562.pdf.

Official repository https://github.com/nairvonmuehlenen/4d_protontherapy_treatmentplanning at ca72f149276d672547b01f92ac36cd3adaf6fa0a (git HEAD verified). Source and paper are symlinks. The intact MIT notice accompanies the source in the non-public test portion of the task package to keep author names out of the participant workspace.

| Paper | Source and relation to the benchmark |
| --- | --- |
| §2.1 Fig 1, Tables 1–2, Supplement B.1 | Simulations/phantom.py build_phantom_oneSphere and interpolate, Simulations/lookup_tables.py Lookups.hu_to_rsp, Configs/config.yaml. Liver, fixed wedge and spherical tumour. HU abscissae shift by 1000. |
| §§2.2–2.3 Figs 2–3, Table 3, §3.1 and Supplement A | TimeCalculation/PreProcess_TimeCalc.py Grider.gridder, TimeCalculation/{SB,SVB,ScannerX,ScannerY,ScannerXY}.py get_order. SVB.py Point, get_time_point and correction_in_x cover motion during energy switching and dwell. We retain the stationary head and sectioned couch, provide machine reservations, and extend timed point selection to competing gate and depth choices. |
| §2.4 Eq 1, Fig 4, Supplement B.2 | Configs/doseTopas_170MeV.mha and Simulations/lookup_tables.py lookup_id_sigma supply depth integral and Gaussian width. Simulations/SimuPT.py Environment.generate_beam uses 2πσ² normalization for round spots. breath_deformation, breath_shift, wed_to_world_deformator, beam_shift and volume_change map motion, cumulative RSP, the 194 mm peak shift and Jacobian into rest dose. Simulations/pre_generate_beams.py Generator generates dose columns. |
| §2.4 Eqs 2–6, Tables 4–5, Supplement B.3 | WeightOptimisation/Optimisation.py objective, soft_radiation_criterion, hard_radiation_criterion, otimizing_weights. Accumulated dose, 10 Gy target, V95, D95 and peak checks. The code uses separate peak coefficients. The paper's 40,000 step single-trace training loop is replaced with robust discrete scheduling and bounded fluence optimization. |
| Eqs 7–8, §§3.2,4.2, Supplement C.2 | WeightOptimisation/utils.py dose_volume_histogram and plot_DVH, main.py. HI and CN are paper evaluation statistics, not implemented by these histogram functions. Regular vs irregular delivery in SB, SVB and XY across 30/40/50 mm diameters motivates scenario replay, dose tails and motion sensitivity. The 7 Gy healthy goal was exceeded even in the published regular simulations. Task limits are phantom-specific engineering criteria, not clinical guidance. |

The linked implementation uses large Torch fields, YAML and pickle intermediates and inconsistent import paths. The CPU port samples voxels directly, uses piecewise rigid lateral shifts, discrete temporal quadrature and measured range settings. It avoids repeated 100³ tensors per spot. This tests the coupled physical core without reproducing full study runtime.

## Reproducibility details

The private extract.py reads the uncompressed little-endian float32 array with x fastest (360 × 220 × 70), reduces the original lookup code in binary64 and writes 360 depth rows. Simulations/lookup_tables.py retains the numeric HU knots. Simulations/SimuPT.py ports the source kernel's elementwise operations to NumPy and uses a clamped interpolator. TimeCalculation/SVB.py retains the original Point class and the order class with a new method signature. WeightOptimisation/Optimisation.py ports the hard criterion to NumPy, retaining its descending rank convention. The controller, new motion and range interface, independent test transport, phantom suite and robust optimizer are benchmark extensions. No external clinical inputs, remote services or training weights are used.

## Repair verification

The ARM64 extraction check mounted the pinned source read-only as `/src` and ran `extract.py` in a disposable copy of the image. All four Python files and the beam calibration matched the pre-extraction SHA-256 values. See `results/repair/upstream.log`. The CT endpoint convention is part of the benchmark's sampled material-frame model. The Fig. 4 density correction and Eq. 1 transverse profile have distinct coordinates at the field boundary. Only the calibration lookup takes the endpoint value. The transverse displacement remains physical.

## Round 1 extensions

The introduction on respiratory gating and repainting (paper.txt lines 106–114) motivates full rescans. The irregular-motion discussion and conclusion (lines 1295–1324) motivate a synchronization signal and changing plans between passes. The feedback tree is a benchmark abstraction of a coarse respiratory classification. It does not assert that the source supplies feedback, measures residual heat or models the electronics of an actual nozzle. The three passes, branch incidence, range-dependent heat per unit fluence, lumped exponential cooling with 28 s time constant, pulse increments and all numerical tolerances are synthetic engineering assumptions for the phantom. No device validation or treatment guidance is implied.

For the Round 1 audit, system-audit.sh checks the original upstream extraction inside the disposable CPU workspace. The same five checksums cover all three engine entry points and the two calibration files. The private reference independently accumulates dose and heat along each path. The fixed worker uses a masked reduction for final dose, and the optimizer models the common history and exclusive branches through overlaps of scenario sets. Results are under results/r1.

## Round 2 extensions

The original stationary nozzle timing, CT calibration, depth-dose reduction, Gaussian kernel, material scoring and hard dose-volume criterion remain linked to the source sections above. The audit in system-audit.sh regenerates five files from the pinned checkout in the task image. An independent scalar path replay is checked against the worker on analytic histories and 120 random policies. The recorded output is results/r2/upstream.log.

The finite packet reservoir models a prescribed incident charge program for a phantom irradiation. The thermal transmission curve models a calibrated loss upstream of the phantom. The exponential law, heat constants, refill amounts, zero final inventory, pass classification, synthetic anatomies and acceptance values are benchmark assumptions. The upstream code and paper supply no calibration for these controller extensions. These assumptions define an offline simulation and carry no treatment recommendation.
