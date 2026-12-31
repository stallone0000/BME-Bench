# Private source ledger

Song Wang, Kexin Lou, Chen Wei, Zhiyuan Sheng, Jiahao Tang, Kaining Peng, Xinke Shen, Shuhao Mei, Liang Chen, Dongfeng Gu and Quanying Liu. A geometry aware framework enhances noninvasive mapping of whole human brain dynamics. Nature Biomedical Engineering (2026). DOI 10.1038/s41551-026-01664-0 (venue and DOI per seed). Full text read from paper.txt, arXiv:2604.25592v1, 28 April 2026, https://arxiv.org/pdf/2604.25592.pdf. Section 6 identifies the code.

https://github.com/ncclab-sustech/gbfs at 99fc7c6e8afbd2e3e68a700c5f1fa1483b90f49e (verified by rev-parse). Keep the accompanying unmodified BSD-3-Clause UPSTREAM-LICENSE with this benchmark in all distributions. It identifies a paper author and is held outside the anonymous solver view. The solver workspace alone is not a distribution package.

|Paper location|Upstream implementation|Benchmark use|
|---|---|---|
|§4.1.1 (1–2), Fig 1a|utils/seeg_with_eeg.py:235–279 calc_eig_from_src, demo_simulation.py:108–117|Two independent surface spectra. Substitute compact irregular folded meshes and a mass-lumped surface stiffness discretization for cached MRI meshes.|
|§4.1.2 (3–4), §4.3|utils/simulation.py:44–129 expand_topomap and prepare_sim_data, demo_simulation.py:14–32|Normal-oriented lead field, reference projection, noise-only half and response half. Substitute analytical homogeneous conductor and NumPy for subject BEM and FIF I/O.|
|§4.1.2 (5–8), Discussion p.18|utils/simulation.py:132–206 make_sigma and process_evoked_sim, compare utils/seeg_with_eeg.py:282–330|Keep bilateral whitening, modal gain, log penalty, regularized solve and synthesis. Eq. 5 labels the log factor covariance, while discussion and actual code use it as precision. Follow code, including replacement of both constant eigenvalues. Extend the prior with an adaptive low-rank factor and preserve physical amplitude.|
|§4.2, §2.2, Fig 2|utils/simulation.py:9–72 add_noise_with_snr and expand_topomap, utils/metric.py:105ff, demo_simulation.py:75–117|Reuse noise scaling, projection and padding. Evaluate signed errors without per-estimate scale matching. Replace unavailable meta-analysis maps and empirical covariance with distributed stimulus responses and correlated electrode noise.|
|§4.4, §§2.5,4.6 and Fig 5|demo_iES.py:20–81,143 and demo_traveling_wave.py:108–196|Motivate spatial localization and rapid temporal dynamics, including depth-dependent sensitivity. Use known moving currents for dynamic scoring, without claiming optical flow or clinical localization equivalence.|
|§3 pp.20–21, §§4.7–4.8|demo_epileptogenic_zone.py:250–414|Temporal priors address the paper's independent-frame limitation. No surgery, SOZ labels, patient data, treatment or clinical safety claims. These are simulated recordings only.|
