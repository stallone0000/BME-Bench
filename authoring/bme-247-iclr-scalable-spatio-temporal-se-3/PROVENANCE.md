# Stage 0 grounding audit

Nima Shoghi, Yuxuan Liu, Yuning Shen, Rob Brekelmans, Pan Li, and Quanquan Gu. *Scalable Spatio-Temporal SE(3) Diffusion for Long-Horizon Protein Dynamics*. ICLR 2026 (venue and year per seed). [Supplied manuscript, arXiv:2602.02128v2](https://arxiv.org/pdf/2602.02128v2.pdf). No DOI supplied.

Seed repository https://github.com/bjing2016/mdgen at verified HEAD `81482a403b91c5a8437046da1d8d321ba97089cc`. The linked checkout's README identifies *Generative Modeling of Molecular Dynamics Trajectories*. The supplied manuscript lists this exact URL in Appendix F, footnote 3, for its MDGen comparison. The manuscript's own project page is https://bytedance-seed.github.io/ConfRover/starmd.

## Paper to checkout mapping

| Manuscript | Source evidence at pinned HEAD |
|---|---|
| §3.1, Eqs. (1)–(3), Fig. 1 | Each new backbone frame uses history and physical stride, with Gaussian translation noise, isotropic SO(3) rotation noise and a conditional score for both. The checkout shares rigid geometry in `mdgen/geometry.py:218`, but `mdgen/wrapper.py:405` samples latent trajectories via an ODE. No STAR-MD score network is present. |
| §§3.2–3.3 and Appendix E, Eq. (33) | Joint causal residue-frame attention, single-feature history caching, perturbed context and local pair updates are absent as a decoder. `mdgen/model/latent_model.py:446` implements separate residue attention over L at fixed time and temporal mixing over T at fixed residue. This is the distinction made in §§2 and 3.2. |
| §3.4 and Appendix A, Eqs. (4)–(5) | The projected dynamics contain a memory integral and fluctuating force. This motivates the nonseparable history mechanism. The block loop in `sim_inference.py` carries the last structure forward without that history. |
| §§4.1–4.3, Appendices C–D, Eqs. (30)–(32), Table 5 | ATLAS 100 ns and extended trajectories through 1 µs use Cα superposition, PCA occupancy, lagged RMSD, autocorrelation, tICA and VAMP-2. Combined frame limits in percent are 4.12 Ramachandran outliers, 7.05 rotamer outliers, 1.29 clashes and 0.2 breaks. These are structural validity criteria. `splits/atlas.csv` and `sim_inference.py` support the comparator data and trajectory generation. |
| Appendix F, MDGen paragraph and footnote 3, paper.txt lines 2136–2159 | Direct match to `sim_inference.py` (`get_batch`, `rollout`, `do`, `main`) and `mdgen/wrapper.py` for checkpoint-based 250-frame blocks at 400 ps per frame. |

Stage 0 fails on missing target method source. The repository implements a substantive comparator. Using it as the official STAR-MD implementation would misattribute the algorithm. No resource-limit failure is inferred.
