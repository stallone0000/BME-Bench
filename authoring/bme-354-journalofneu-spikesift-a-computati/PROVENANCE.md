# Private grounding

V Georgiadis and P C Petrantonakis (2025). SpikeSift: a computationally efficient and drift-resilient spike sorting algorithm. Journal of Neural Engineering. DOI 10.1088/1741-2552/adee48. Methods and page references follow the supplied full text, https://arxiv.org/pdf/2504.01604.pdf (v2, 11 June 2025).
Official repository https://github.com/vasilisgeorgiadis/spikesift at d844391bba628e57d3976e0500e607556ec267d2 (local HEAD checked). Paper and repository links point to the prefetched originals. MIT notice retained in the private verifier portion of the task bundle.

## Concordance (equations are unnumbered)

| Paper | Source under spikesift/ | Scope |
| --- | --- | --- |
| §2.1.1 pp 5–6, four box convolutions per Gaussian and difference | _cython/preprocessing.pyx apply_bandpass_filter, _core.py CyclicBufferContext.initialize_buffer | live kernel specialized to int16 and widths 2,4 at 20 kHz |
| §§2.1.2–3 pp 6–7, θ = −κ MAD, threshold excess S and summed lag difference H | _core.py CyclicBufferContext, _cython/preprocessing.pyx transpose_and_compute_minima and compute_drift_heuristic | supplied acquisition epochs replace segmentation |
| §2.2.1 pp 7–9, maximal cumulative excursion, nearest sites, 2 ms Wi and average Wx | _core.py detect_and_cluster_spikes, _cython/detection.pyx compute_amplitude_scores, detect_spike_peaks, extract_waveforms | live snippet extractor, all local sites, curated calibration units |
| §2.2.2 p 9, Rayleigh projection, squared centroid distance times minimum count, ordered maximum channel differences and relative λ | _cython/clustering.pyx compute_principal_projection, compute_optimal_threshold, compute_inter_channel_differences, perform_hierarchical_clustering | known identities replace de novo binary splits |
| §2.2.3 p 10 and Fig 3, v·T ≥ T·T/2 then recluster, Nmin and average subtraction | _core.py detect_and_cluster_spikes, _cython/clustering.pyx perform_final_clustering and _cython/subtraction.pyx subtract_average_waveform, update_spike_statistics | extend the within-segment loop to account for event gains and collisions |
| §§2.3.1–3 pp 11–13, peak amplitude vector, axial linear interpolation and edge hold, symmetric ±δ/2 Euclidean assignment minimizing total cost | _cython/subtraction.pyx compute_average_spike_amplitude (implementation uses mean of minima), _cython/alignment.pyx simulate_drift and _core.py find_optimal_assignment | live axial interpolation on whole templates against a fixed reference frame, unknown continuous displacement replaces discrete adjacent-pair assignment |
| §§3–5, §6 pp 20–21 | core.py perform_spike_sorting, merge_recordings, map_clusters | follow-up alignment against earlier sorted units suggested for intermittent firing. Paper uses 12 paired recordings and 13 simulations with noise, short records, bursting, linear, nonlinear and abrupt drift. Its ±0.5 ms matching and FP/FN motivate identity-locked scoring. |

This is a controlled engineering extension with small analytic extracellular phantoms, not a reproduction of MEArec, the 384-channel runs, or patient validation. The paper reports no intervention safety limits. Refractory, coordinate and amplitude constraints here govern physical plausibility only.

## Source footprint and verification

The public arraycore package is a trimmed fork. preprocessing.pyx takes the filter from lines 1–188 and specializes the fused raw type. alignment.pyx retains the complete interpolation implementation. detection.pyx takes the imports and extract_waveforms kernel at lines 181–end. All three are normalized to LF. build.py uses the extension construction pattern from setup.py. registration.py retains find_optimal_assignment from _core.py:655 onward for compatibility. The editable _core.py adapts the original five-site selection, waveform extraction and half-energy feature gate to supplied templates. The two Python estimators are extension points. The three compiled operators are compulsory at inference even when both Python estimators are replaced.

The final reference implements its own covariance-weighted template selection, local overlap corrections, short-interval gain prior and competing nuisance fit. These additions, 1 s acquisition units, analytic forward fields, calibration identities, five score axes, hard constraints and limits are benchmark design choices. The paper does not specify these values or claim these results.
