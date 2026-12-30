# Source audit

Seed citation — Welland MJ et al. Automated reanalysis of genomic data for rare disease diagnostics at scale. Nature Medicine (2026). DOI 10.1038/s41591-026-04477-5.

The supplied full text is the earlier **Scalable automated reanalysis of genomic data in research and clinical rare disease cohorts**, Welland MJ et al., medRxiv, posted 21 May 2025, DOI 10.1101/2025.05.19.25327921. Section and line references below refer to this local version, not to a checked journal PDF. https://www.medrxiv.org/content/medrxiv/early/2025/05/21/2025.05.19.25327921.full.pdf

Code availability (paper.txt 1334–1336) identifies https://github.com/populationgenomics/talos. Local git HEAD verified as 1b002ed54cd0659e7c86a58f0fbaf33a8a0e7a29. All paths below relative to src/talos. MIT notice retained intact. No participant data, remote resources or model weights used.

| Paper | Implementation at pinned HEAD | Benchmark boundary |
|---|---|---|
| Fig 1 and Methods 860–989, static annotation and changing resources | run_small_filtering.py label_variant, write_gene_rows, vcf_streaming.py, unified_panelapp_parser.py | Begin with annotated diploid heterozygous calls, per-release classifications and panel status. Upstream now streams VCF. No recreation of Hail or external clinical databases. |
| Methods 989–1120, gene eligibility, primary vs supporting evidence and variant modules, 1158–1201 frequency and aggregate ratings | run_small_filtering.py 300–365, vcf_streaming.py 114–132 is_pathogenic and first_value, moi_tests.py _partner_passes_checks | Vendored gene/transcript, high-impact, missense, benign, population and callset kernels. Configured primary reviewed pathogenic or disruptive, supporting missense. No learned predictor execution. |
| Methods 1037–1059 recessive segregation and Fig 1 | utils.py 943–984 find_comp_hets, moi_tests.py 546–583 comp_het_explains_disease_in_family and 641–721 RecessiveAutosomalCH, validate_moi.py apply_moi_to_variants | Direct phase-aware partner enumeration and parent checks. Extend to uncertain parental origin, fragment linkage, sibling co-segregation and new mutations. |
| Results 200–354 and Fig 2, burden vs sensitivity, Supplementary Tables 1–2 | validate_moi.py, utils.py generate_summary_stats | Low parental coverage through absent parents, missed second hits and burden of false review. Synthetic outcomes are segregation events, never clinical diagnoses. |
| Fig 4 and 447–470, iterative evidence, Methods Outputs and confirmation 1229–1260 | utils.py annotate_variant_dates_using_prior_results and _carry_history_forward | New pair-level history exercise, keyed by loci with evidence upgrades and panel changes. Manual review only. |

No numbered inference equations in these sections. The paper specifies decision trees. Probabilistic sequencing and sibling model, loss functions and review policy are engineering extensions for this benchmark. Other inheritance modes, phenotype matching (hpo_flagging.py), raw calling, HTML, and clinical confirmation are outside scope.
