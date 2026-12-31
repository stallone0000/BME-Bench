# Private source record

Qihao Duan, Bingding Huang, Zhenqiao Song, Irina Lehmann, Lei Gu, Roland Eils and Benjamin Wild. “JanusDNA: A Powerful Bi-directional Hybrid DNA Foundation Model.” NeurIPS 2025 (venue/year from seed). [Full text, arXiv 2505.17257v4, 28 Oct 2025](https://arxiv.org/pdf/2505.17257v4.pdf). The supplied PDF says preprint under review. No DOI in seed.
[Official source](https://github.com/qihao-duan/janusdna), verified HEAD 3f449542529a2948d73062514cf9844705a4277a. See local symlinks. Apache 2.0.

## Crosswalk

Unless indicated, symbols are in janusdna/modeling_janusdna.py.

* §2.1 (1–2) contrasts causal and masked objectives. §3.1 (3), Figs 2–4 score all sites excluding each site's own observation. See JanusDNAForCausalLM.forward, cross_entropy (2562, 2686ff). Adapted to held-out-cycle log scores.
* §3.1 (4–5), Fig 1C independent prefix and suffix streams. BiJanusDNAMambaSeperateWrapper.forward (1917ff), JanusDNAMambaMixer.slow_forward (1553ff) show the two-stream and portable scan paths. Here the solver extends the fusion module with its own statistical directional encoders for noisy observations, replacing trained encoders.
* §3.1 (6), Fig 1E → JanusDNAFlexAttention.forward lines 537–638 including create_janus_mask and repeat_kv lines 232–247, then JanusDNAModel.final_fusion_repos_formasked (2244–2263). These are the executed source excerpts. Use fixed positional query/key geometry, CPU dense attention and identity value/output maps in place of trained projections and compiled sparse attention. Preserve all four mask branches and asymmetric endpoints. No causal label shift on top of repositioning.
* §3.2 (7–9) → load_balancing_loss_func and JanusDNASparseMoeBlock.forward (116,1680). §3.2 and App. B.1.2 strand pooling → src/dataloaders/utils/rc.py, string_reverse_complement. These training and optional pooling components are outside this reduced inference task. Reverse-time scan on one strand does not complement it.
* §§4.1–4.2, App. B → src/dataloaders/datasets/{hg38_dataset,genomic_bench_dataset,nucleotide_transformer_dataset,DNAlong_benchmark}.py and evals/evaluate_auroc_janus.py. HG38 single-base pretraining, 5-fold accuracy, 10-fold MCC/F1/accuracy and long-range eQTL AUROC are context only. The evaluation adapts the all-token and middle/end prediction experiments of §3.1 and Appendix B to synthetic nonfunctional panel reads. No clinical intervention, safety thresholds or patient data in this model. No attempt to reproduce full pretraining or reported accuracy.
