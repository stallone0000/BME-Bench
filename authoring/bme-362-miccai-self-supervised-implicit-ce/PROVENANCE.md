# Private grounding

Dexuan Li, Yupeng Wu, Chenglong Wang, Hanlin Liu, Hui Zheng, Jianqi Li and Guang Yang. *Self-Supervised Implicit CEST Reconstruction via Physics-Informed Lorentz Encoding*. MICCAI 2026 (venue per upstream README and seed), arXiv 2607.06132v1. https://arxiv.org/pdf/2607.06132v1.pdf . No DOI supplied. Full ten-page local text and PDF linked here. The repository linked in §3.1 is https://github.com/ldxfairytail/lorentz-encoding at 397f1fdb22d09a5291d1b5b42965f11c63bf2c80 (verified locally). No license file found in the snapshot. Review rights before redistribution.

Paths relative to CEST/

| Paper | Released implementation | Use here |
|---|---|---|
| §2.1 Fig. 1, Eq. 1, §2.3 | networks.py INR.forward, SplitCoordinateEncoding, setup_model.py setup_model, multires_hash_encoding/modules.py MultiresEncoding and DenseEncodingLevel, interpolate.py nd_linear_interp | Extend INR with per-slice inverse fitting. Retain continuous spatial interpolation for acquisition and separate spectral features. Replace learned hash + six-layer decoder with a spatial coefficient grid and fixed quantitative decoder. |
| §2.2 Eq. 2 and Table 1 | multires_hash_encoding/modules.py LorentzEncoding.forward, clip_params and default_configs.py configs | Extract and batch the four pool profiles per pixel. Use physical ppm and paper FWHM, passing half widths to the released kernel, which divides displacement by gamma directly. Use one line per pool with measured nonwater shapes, fit water width and field shifts, apply bounds in physical units. |
| Fig. 2, §§3.1–3.2 | INR_dataset.py _train_ppms, get_train_test_dataset, RandomPointsDataset._get_point_coords and data/example/offsets_dense.csv | Use actual pattern lists, and all 97 CSV offsets including both endpoints. Do not drop first two entries as dataset loader does or divide by 50. |
| §§2.1,3.2,4.2 | Trainer/Trainer.py _train, _test, setup_model.py, default_configs.py | Only sparse measurements are available to the fitter. Deterministic joint slice inversion replaces 10,000 stochastic epochs (paper reports about five minutes per slice). |
| §3.3 Table 2, Figs. 3–4, §§4.1–4.2 | Trainer/Trainer.py _test, README quantitative fitting exclusion | Evaluate unseen spectral error, fine spatial detail, and APT, NOE and MT amplitude errors directly against phantom truth. Add acquisition consistency with unknown pose. Downstream fitting is absent upstream. No external toolbox. |

The paper used corrected healthy human 3T slices, retrospective 21/29/39-offset sampling, and PSNR/SSIM. This benchmark uses simulated sparse scans with residual field errors, translations, missing samples and artifacts. These are extensions. No human images, diagnostic claims, treatment limits or clinical safety thresholds are implied. Physical bounds enforce plausibility. This benchmarks the constrained continuous reconstruction mechanism, not reproduction of the reported network scores.

## Extraction audit

The snapshot uses no pretrained assets for the encoder. The public tree contains no bundled de-identified data. Source paths and one-based line spans in the checkout are as follows.

* CEST/networks.py lines 1–3 and 22–90 retain the split coordinate and INR classes. The task adds the fit_scan entry. It is the sole interface to candidate fields. The legacy MLP forward is available but optional.
* CEST/multires_hash_encoding/modules.py lines 21–128 include the released spectral class. Rename to PoolBank and add the batch adapter and the two rendering functions. The released forward expression is unchanged. The batch adapter supplies voxel-wise learned line parameters in lieu of a shared initialized feature bank. Bounds are enforced on the returned physical state rather than via the training loop's segment clipping.
* CEST/multires_hash_encoding/interpolate.py retains the interpolation and coordinate code, removing the two deprecated JIT decorators. The hidden acquisition renderer calls nd_linear_interp directly, using row/column rather than normalized coordinates.
* CEST/INR_dataset.py lines 113–129 supply protocol() in the private phantom generator. Its three lists are the source of exact acquired ppm values. The dense vector was checked against the full data/example/offsets_dense.csv. The target cube excludes each protocol's acquired offsets from interpolation scoring.

No named algorithm block appears in the paper. The actionable procedure is specified by §§2.1–2.3, Fig. 2, Table 1 and the optimization description in §3.2. §3.1 reports 18 consented healthy participants, 3 T, FLASH TR 4 ms, 256 mm field of view, 2 × 2 × 10 mm voxels, 28 Gaussian pulses, 0.6 μT and 3 s. The task uses a cropped synthetic field of view with the same in-plane spacing. It does not simulate the full RF pulse sequence or imply validation on pathology.
