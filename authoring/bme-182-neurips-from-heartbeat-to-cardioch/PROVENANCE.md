# Private grounding record

Ziquan Wei, Tingting Dan and Guorong Wu, “From Heartbeat to Cardiochoreography: A Mechanics Foundation Model for Individualized 4D Cardiac Motion Generation Conditioned on Electrophysiology,” 40th Conference on Neural Information Processing Systems (NeurIPS 2026), 2026. No DOI supplied. [Full text](https://chrisa142857.github.io/time2track/paper/time2track_neurips2026.pdf). The local text and PDF links point at the prefetched 25-page manuscript. Appendix A.1 identifies the [official repository](https://github.com/chrisa142857/time2track). Local git HEAD verified as `0a9da5232b6902dccf2fcf3db0a50019fe4c8745`.

| Manuscript | Upstream path and scope |
|---|---|
| §1 Fig. 1, §3 Eq. 1, §4 and A.2 | `generate_4d_heart.py:preprocess_ecg,read_rest_mesh,main`, `data_prep/align_ecg_to_mri.py`, `src/dataset/ukbiobank_dataset.py`. 12 leads at 500 Hz, 600 samples, rest plus 49 3D frames. `data_prep/ecg_delay_matrix.py` implements the classical fiducial alternatives. |
| §3.1 Eqs. 4–5 | `src/model/ecg_mesh_model.py:DelayWaveECGEncoderV4.__init__,_morph_tokens,_delay_descriptor` imports an external PhysioWave backbone. The code pads morphology and pools it despite the description in §3.1(e). |
| §3.1 Eqs. 6–7, Fig. 3, Table 4 | Same file lines 2091–2136. Detail-only, unpadded circular normalized cross-spectrum, centered lag window, scale temperatures, expected lags, reference subtraction, entropy. |
| §3.1 Eqs. 8–9, Fig. 2d–e, A.3 | Same file lines 2047–2075, 2145–2166 and 2211–2234. Window-scaled dyadic phase, sine then cosine, per-lead/scale projection, zero-initialized gate and concatenation. V4 matches the paper's phase embedding. The CLI defaults to V3, which projects groups of scalar lags instead. |
| §3 Eqs. 2–3, §3.2 Eqs. 10–11 | `src/train_ecg_mesh.py`, `src/model/ecg_mesh_model.py:ECGCondMDM.forward`, `src/model/mdm_dit.py`, `src/pipeline_ecg.py:ECGTrajPipeline.__call__`. Noisy trajectory with prepended rest, spatiotemporal conditioning, rest residual, guided sampling. |
| §4 Tables 1–3, Figs. 4–6, A.5–7 | `eval_vertex_multiscale.py:_detrend,_rv_per_vertex,_sample_diversity`, `eval_facearea_multiscale.py:compute_frame_areas_batch`, `reproduce/metrics/paper_metrics.py`, `src/eval_ecg_mesh_rest_override.py`, `src/collect_ecg_delay_maps.py`. Point, speed, area, intersubject diversity, timing, noise and missing leads including loss of II. |
| §5, A.1–2 | The publication has 40,577 filtered pairs, 80/20 split, predominantly healthy, limited delay window and control mesh resolution, no validated clinical safety bounds. UKB access restricted. No diagnostic claims for this engineering phantom. |

## Scope decision

The implementable contribution isolated in Tables 5 and 7 is multiscale inter-lead conditioning. The source for its delay descriptor and phase embedding is self-contained given detail bands. These operators and the reference-lead clock remain in the forward path on both sides of the inverse problem. The benchmark uses calibrated synthetic morphology, fixed bands and a deterministic ventricular deformation readout to test recovery under sensor corruption. It does not claim to reproduce the trained diffusion network, UKB accuracy or clinical outcomes. The external backbone and 6.4 GB all-model archive in README and download_ckpts.sh are unnecessary. No patient arrays or trained weights are copied. The following notice accompanies the locally adapted source in this private authoring package.

MIT License

Copyright (c) 2026 Ziquan Wei, Tingting Dan, Guorong Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Exact executable boundary

The small vendored excerpt lives in `environment/ecg_mesh_model.py` inside an adapted Encoder. The V4 lag method and phase lift have identical executable ASTs to their source. See `prove.py` for the comparison. The frequency construction also comes from V4. Three calibrated filters and time gates replace the unavailable trained selector. The phantom uses fixed temperature parameters and reads the low phase bands instead of the trained attention layers. The reconstructed 12 × 600 signals follow the 500 Hz convention and 50-frame rest-plus-motion convention. The 192-point, open ventricular wall is synthetic. Its timing, axial shortening, circumferential contraction, twist, regional tracking observations, noise law and inverse problem are benchmark-specific. The sixth-axis area measurement uses oriented triangles. The noninversion and excursion limits are synthetic instrument validity checks. No manual clinical thresholds, diagnosis, real-patient fidelity or diversity claims follow from them.

## Round 1 extension

The extracted encoder and the ventricular geometry are byte-identical to the archived environment. The fixture lever, retained load dynamics, per-rig lead sensitivity, periodic displacement readout, streaming schedule, beat-increment error and all-pairs delay score are custom engineering models and acceptance criteria. They are not measurements or clinical claims from the manuscript. The original source comparison in prove.py remains applicable. The private source attribution and license above apply throughout.

## Round 2 extension

The V4 methods, fixed encoder prefix, numerical phantom and phase-dependent deformation geometry still have the same source boundary. The intermittent collar optics, eccentric loading, dual-path ECG acquisition, cyclic velocity-derived dissipated work per unit damping, retained work and complementary triangle validity are synthetic engineering extensions. They test registration and time integration of the reconstructed trajectories. The unit-damping calculation is a fixture model and makes no claim to measure clinical ventricular work. The authoring controls retain the recovered Round 1 submission separately from the upstream excerpt.
