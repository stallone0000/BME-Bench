# Private source record

D. Brüggemann, E. Krymova, F. Ozdemir, J. von Spiczak, S. Kozerke, S. Mora, R. Manka, M. Salzmann and O. V. Demler. A latent ODE approach to full-cycle biventricular cardiac motion modeling from cine MRI. Medical Image Analysis (2026), 104376. DOI 10.1016/j.media.2026.104376. Full text https://arxiv.org/pdf/2606.26718.pdf (local v2). Official repository https://github.com/brdav/cardiac_latent_ode at 7a4b8a20f4c5d7451bf5cdba367bed311d0b5d3c (verified with git rev-parse). The three local links target the prefetched originals. MIT notice carried intact under the pseudonymous account handle.

Paths below relative to src/cardiac_latent_ode.

* §3, Fig. 2 and §3.1 Eq. 1 ↔ model/model.py forward and _build_time_grid, model/modules.py PriorEncoder. Standardized ED deviations motivate the calibrated prior scales. No trained prior or participant data are redistributed.
* §§3.2–3.3 Eqs. 2–3 ↔ model/modules.py ODEFunc.forward, set_phase_trajectory_context, PhaseWarpModule.forward and Decoder._integrate_ode. engine.py retains the first three methods, the uniform left-edge phase quadrature and interpolated context. Fixed calibrated tanh dynamics with midpoint integration and periodic baseline correction replace fitted weights and adaptive integration. The paper itself does not enforce cycle closure.
* §3.4 Eq. 4 ↔ model/modules.py Decoder.forward and model/spiral_conv.py SpiralConv.forward. A reduced separable graph readout uses ordered ring neighborhoods on paired closed cavity phantoms instead of a learned three-level hierarchy.
* §3.5 Eqs. 5–6 ↔ model/modules.py PosteriorEncoder.forward, model/model.py forward and model/loss.py BetaVAELoss. The challenge replaces dense token inference with robust inverse estimation under missingness, clock distortion and breath-hold error. It retains the posterior interface within an adapted module. No variational training required.
* §4.1 and Table 3 ↔ trainer/metrics.py second_difference and reconstruction_metric_sums (retained), utils/mesh_processing.py signed_volume_ml and _polyline_length_bvtc (closed-surface volume by oriented triangles, retained arc routine). §§4.4–4.6 and Figs. 5–7 motivate volume curves, two chambers and heart-rate dependence. §5 discusses registration bias, temporal inconsistency and lack of external validation. The paper excludes measured EF below 10% for QC. Added geometric and clock limits are phantom QA only.
* §3.6 Eqs. 7–9, §§4.2,4.7, Appendices C/E/G ↔ predict.py, utils/survival_analysis.py and notebooks/survival_analysis.ipynb. Prognostic modeling, cohort endpoints and uncertainty studies are outside this reconstruction benchmark. No inference of clinical risk or replication of cohort results.

## Extract audit

The following syntax trees matched exactly using source_audit.py. All ranges are inclusive.

```
model/modules.py:31-39 = modules.py:7-15 init_weights
model/modules.py:131-178 = modules.py:18-65 PhaseWarpModule
model/modules.py:181-257 = modules.py:68-144 ODEFunc
model/spiral_conv.py:6-52 = graph.py:6-52 SpiralConv
trainer/metrics.py:36-50 = measures.py:5-19 second_difference
trainer/metrics.py:53-106 = measures.py:22-75 reconstruction_metric_sums
utils/mesh_processing.py:397-411 = measures.py:78-92 _polyline_length_bvtc
```
