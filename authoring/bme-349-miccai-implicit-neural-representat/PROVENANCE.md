# Private source record

Andrew Bell, Yan Kit Choi, Steffen E Petersen, Andrew King, Muhummad Sohaib Nazir, and Alistair A Young. “Implicit Neural Representations of Intramyocardial Motion and Strain.” STACOM 2025 at MICCAI 2025, Daejeon (venue detail from upstream README), arXiv:2509.09004v4, 25 Sep 2025. https://arxiv.org/pdf/2509.09004.pdf (seed DOI empty).
Official source https://github.com/andrewjackbell/displacement-inr at d2d88b11fb6c86ddc577b617e199712150328dc3, checked with git rev-parse. Local read-only symlinks paper.pdf, paper.txt and upstream-repo. No license file or copyright notice in the checkout. The attribution links in networks/mod_siren.py and utils/diff_strain.py point respectively to https://github.com/uncbiag/NePhi and https://github.com/EdwardFerdian/mri-tagging-strain.

## Crosswalk

- §2.2 Eqs (1),(2), §3 Fig 1. Material coordinates plus displacement, with frame-pair conditioning. See dinr.py _prep_images, _prep_coords, _encode, _forward_step lines 42–135, test lines 284–325. networks/encoders.py GlobalAndLocalEncoder and networks/layers.py implement the training encoder. networks/mod_siren.py SinLayer and ModulatedSiren.forward implement the unnumbered modulated sine equation and ReLU modulation networks.
- §3.1 unnumbered position, Jacobian, latent and total losses. dinr.py train.step lines 153–175 and 198. Code uses component MSE, squared determinant residual and vector norm versus the paper's squared distance, absolute determinant residual and mean squared code. utils/autograd.py displacement_gradients builds F and Green strain, ignoring the time column. utils/grad_strain.py xy_strain_to_rc supplies the radial projection.
- §§4.1–4.3. images_points_dataset.py IPDataset and utils/cropping.py load cropped sequences and 168 points. run_experiment.py Config defines the 128 crop, 32 latent, 256 width and omega 15. The repository loops over three *additional* hidden layers. The paper trained for 14 epochs on 3244 cases, validated on 812 and tested on 452, with 40 inter-observer comparisons. The three external comparators and clinical assets are not bundled.
- §4.4 Eq (3), Tables 1–2, §§5–7. utils/diff_strain.py calculate_all_strains uses 24 spokes × 7 wall layers, cyclic edges and transmural chords, with use_linear_strain=True matching Eq (3). Tracking RMSE, GCS and GRS error compete with incompressibility. No hard clinical cutoffs in the paper. Motion blur, fading, through-plane effects, observer variation and point overlap motivate the stressors and the benchmark's own orientation checks.

## Offline adaptation

Replace population training and its unavailable checkpoint with per-sequence latent estimation from noisy sparse supervision and complex tag harmonics. Retain the source image pairing and forward path, with an annular coordinate chart, a compact fixed one-hidden-layer instance of the modulated network and a signed latent adapter. Render through the actual PyTorch layers and differentiate in physical Cartesian coordinates. Use the source strain implementations with explicit double precision. Synthetic data, time sampling, stresses, local and temporal errors and thresholds are benchmark additions. This is an inverse problem extension, not reproduction of the reported population scores.

## Shipped file lineage

| Pinned source | Clean destination | Execution |
|---|---|---|
| networks/mod_siren.py | environment/layers.py | SinLayer and renamed ModulatedField. Removed adaptation URL and model label. |
| dinr.py | environment/field.py, environment/motion.py | Motion retains _prep_images (NumPy repeat) and derivative and reshape path of _forward_step. The tracker overrides the frame-code entry point. Replaced patient encoder and model configuration with a calibrated annular decoder. |
| utils/autograd.py and utils/grad_strain.py | environment/gradients.py | Spatial differentiation with dtype-preserving allocations and xy_strain_to_rc. Omitted plotting. |
| utils/diff_strain.py | environment/chords.py | Linear chord strains. Removed upstream URL and aligned the endocardial label comment with array order. |
| §3.1 loss family and §4.4 evaluation | solution/motion.py and tests/verify.py | Robust track term, centered determinant penalty for apparent area changes, code regularization and source strain routines. |
