# Source record (private)

Jonas Emrich, Karin Narushima, Lena Wunderl, Philipp Wunderl, Tobias Jensch, Maximilian Huber, Peter Ewert, Peter Fierlinger, Annette Wacker-Gussmann and Reinhard Heckel. “Automated Fetal Magnetocardiography Reconstruction Using a Biophysical Forward Model.” IEEE Transactions on Biomedical Engineering, 2026. DOI 10.1109/TBME.2026.3745242. Full text https://arxiv.org/pdf/2610.32682v1.pdf (23 October 2026). Local links paper.txt, paper.pdf and upstream-repo refer to the prefetched originals.

Official https://github.com/mli-lab/fetal_magnetocardiography at fad13fa8099e3bbdd00e4aa9901e79d5fba668ba (verified with git rev-parse HEAD). README declares GNU GPL v3 for academic and research use. No separate license file or copyright headers on the extracted routines. Keep GPL v3 and change notice with the source.

| Paper | Upstream path and interpretation |
|---|---|
| §2.1 and Fig. 1 | fmcg/configs/measurement_config_2026_05_07.py axis_mask and fmcg/utils/data.py generate_array_coordinates. Task uses paper pitch 4 cm in xz with normal y, alternate in-plane axes, 250 Hz reconstruction clock. |
| §2.2 and S1 (S1–S3) | fmcg/pipeline/preprocessing.py, fmcg/signal/filtering.py and artifact_removal.py. Task starts at reconstruction rate and stresses unflagged transient corruption. No patient preprocessing required. |
| §2.2.4 (1) | fmcg/signal/whitening.py get_whitening_matrix. Noise-only calibration, same transform on data and model. |
| §2.3 (2–4) | fmcg/fitting/field_model.py ForwardModel.forward_linear and forward_temporal. Masked and complete 3S × 6 projections, SI inputs to µT. Trimmed CPU source in environment. |
| §2.4 (5–6), S6 | fmcg/fitting/inverse_solver.py InverseSolver.__init__, initialize_parameters, loss (twostep, whitened pseudoinverse) and solve, fmcg/fitting/_inverse_utils.py mse. Adapted for blockwise inputs and split estimation. Original 500-step Lamb and group scaling are optional implementation choices. |
| §2.4.1 (7–9), S3 (S4–S6) | fmcg/fitting/_inverse_utils.py lagged_windowed_correlation and correlation_penalty, inverse_solver.py corr_m. Paper centers windows then pads, code unfolds shifted windows then centers. Benchmark tests residual leakage at maternal events instead of enforcing this particular penalty. |
| §2.5, §§3.2–3.6, S4, S7 | fmcg/analysis/heartbeats.py, heartbeat_averaging.py, ecg_segment.py. Selective averaging and vector morphology motivate waveform recovery. Rate alone cannot label sources. Real-data agreement (31 measurements, 22 healthy subjects) is not absolute validation. No delineator training, diagnosis or pathological claims. |
| §3.1, Fig. 3, S5 Figs. S6–S8 and (S7) | fmcg/utils/synthetic_data_generation.py generate_synthetic_dipole_signals, generate_dipole_movement, generate_synthetic_fmcg_recording, fmcg/utils/field_metrics.py, fmcg/fitting/basis.py PiecewiseSigmoidBasis, _inverse_utils.py tv and inverse_solver.py r_tv. Moving positions held for one second, jointly reconstructed with both moment vectors. Benchmark uses generated vector loops, colored environmental noise, known physical scale, no gain matching. No downloaded recordings. |
