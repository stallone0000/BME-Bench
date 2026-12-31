# Private source record

Kutay Ugurlu, Gozde B. Akar, and Yesim Serinagaoglu Dogrusoz. “PULSE: A DL-Assisted Physics-Based Approach to the Inverse Problem of Electrocardiography.” IEEE Transactions on Biomedical Engineering 72(4), 1328–1339, April 2025. DOI 10.1109/TBME.2024.3501732. The paper links the official code on p. 1328.

- https://repository.tudelft.nl/file/File_75f2cbec-aca3-4090-8ae9-ed96621b2128
- https://github.com/kutay-ugurlu/pulse-proximal-unrolling-for-learning-solutions-in-ecgi
- Verified HEAD 51f4c46225a8ac804a682f4f94219f80b8be2de4. Read-only links here point to the prefetched sources. No separate repository license file found. Check redistribution rights before public release.

| Paper | Source and use |
|---|---|
| II (1)–(3), III.A–C, IV.B–C | GeometricVariation/Forward.m and Run_forward.m implement the boundary element simulation and lead selection. Use the stored GeometricModels/AlreadyReordered_{HLT,HT}_*.mat outputs for original and x −37°, y −7°, z +21° rotations. HLT includes lungs, HT omits them. The original uses HLT to simulate and HT to invert at 20 or 30 dB. |
| II.A (4)–(7), Fig. 1, III.G | model_utils.py DFBlock and test_model implement augmented normal equations around z, zero initialization followed by an analytical step around the first estimate. train_reg.py selects one unroll and 1.75e−4. The task keeps the analytical implementation and inference sequence, changes penalties and adds a final fidelity update. |
| II.A (6b), (8a,b), Fig. 2, III.D | models.py normalize_by_axis, denormalize, LSTM_UNet.forward and ECGI_Denoiser implement the learned prior. Retain the normalization wrapper and replace its neural core with an open prior extension. Trains and Regs contain placeholders only. Use deterministic empirical adaptation to a paired recording instead of offline network training. |
| III.A,D,E, Algorithm 1 | dataset.py in_data_batch_completer and model_utils.py test_model split and overlap 64-sample sequences. Here the entire beat is available. create_test_data_different_geoms.ipynb reindexes TestData/EP by GeometricVariation/newnode_order_3.mat and remaps bad leads. GeometricVariation/reordered_epigeom490corrected.mat supplies the sock coordinates. |
| III.F (9), IV.A, Figs. 4–7 | metrics.py relative_error and correlation_coefficient give temporal and spatial comparisons. SpCoh/LocalActTime.m uses the most negative smoothed gradient. SpCoh/SpCoherentActTime.m reconciles with adjacent lags. AT_and_LE.m scores AT correlation and Euclidean distance to the earliest valid vertex. This benchmark uses local time error with a shorter smoothing window and separately tests slope and clean forward error. |
| V.D | The paper uses simulated BSPs from single-site canine ventricular pacing. It does not establish safety limits for patients or generalization to arbitrary arrhythmias. Follow-up deformations, artifact regimes and time-dependent model mismatch are benchmark extensions. All hard bounds are simulation checks. |

The original full cohort and commercial postprocessing are unnecessary. Only cleaned numeric data and relevant Python fragments are used. This is a research phantom, not a replication of the paper's results.

## Numeric extraction

The private extract.py is run with the upstream root mounted read-only as working directory and a separate output directory. The sorted 17 EP files supply the historical voltage traces. Flagged rows are imputed from valid nodes with distance weights. Temporal smoothing (1.15 samples), spatial centering, six-sample endpoint tapers and 25 ms quiet padding give the reference arrays. No identifying MATLAB metadata or source text is carried in the NPY files. The two operators in each geometry are centered in both electrode and source dimensions. The current fixtures.py supplies a nominal operator and mixes the paired model into the simulated torso signal with static or time-dependent weights. Clinical pacing labels are unnecessary because timing metrics use only the waveforms.

The reference learner uses the historical spatially indexed waveforms as a nonparametric prior and fits smooth timing, amplitude and mid-beat deformation coefficients per new measurement. The code does not ship a checkpoint or claim a trained reproduction of Fig. 2.

For the final spatial criterion the implementation follows calculate_rdms.m on active maps with a small norm floor. For centered nonconstant unit maps, squared distance equals twice one minus the spatial correlation in (9). Each distance is taken before frame averaging. This preserves the map comparison while reducing the influence of isolated frames.

## Repair evidence

The response of the two consecutive Eq. (7) updates on a measured singular component is s/(s²+λ) times (1+λ/(s²+λ)). With λ = 2e−6 this response determines the observation passed to registration through the denoiser input. The final Eq. (7) update uses λ = 7e−4. The robust recording correction, empirical timing and gain fit, and graph-regularized residual are original benchmark extensions. The published network weights are unnecessary. The offline generator uses the archived experimental voltages and precomputed BEM operators. No MATLAB runtime or new data downloads are involved.
