# Private grounding record

Porubsky D, Dashnow H, Sasani TA, et al. Human de novo mutation rates from a four-generation pedigree reference. Nature 643(8071), 427–436 (2025). Online 23 April 2025. [DOI 10.1038/s41586-025-08922-2](https://doi.org/10.1038/s41586-025-08922-2). [Publication and version record](https://pubmed.ncbi.nlm.nih.gov/40269156/).

The [publisher PDF](https://www.nature.com/articles/s41586-025-08922-2.pdf) has 31 pages, including Methods, extended data and reporting summary. Its first page gives the DOI and online publication date at lines 5–8. The August 2024 date is the receipt date. The active symlinks point to published.pdf and its complete default pdftotext extraction published.txt in the prefetch directory. Line references below count LF delimiters in that extraction. The published mean of 65.3 TR events per sample (550–553) is context only. Grading uses simulated transmissions.

| File | SHA-256 |
|---|---|
| paper.pdf | de1852a2bfdf8cf2a514cc85c942fdf33cfdbfbb86fb3c00125efda89c0864ac |
| paper.txt | 8b24945c36ee5926836bac72c118b06606ccec40caab5d108d4c70f93ca72e79 |

Official source https://github.com/platinum-pedigree-consortium/platinum-pedigree-inheritance at e12aca6b49ee7208952467db4a2a9e2f79b98efb (local git HEAD verified). The text explicitly links this repository at 2194–2196 and 2346. All three inputs are symlinks. No family data or caller outputs are redistributed.

## Methods and operators

The relevant Methods specify algorithms in prose without numbered equations. The correspondences below use that wording and source symbols.

| Full text | Source and role |
|---|---|
| Abstract 24–40 and pedigree consistency 2331–2346 | Four grandparental origins A/B and C/D distinguish transmissions that a trio alone cannot resolve. code/inheritance_vectors/prepare_snps.py filter_variant, parent_info and assign_haplotype_snp identify informative parent-specific biallelic markers. code/rust/src/bin/concordance.rs concordant checks unordered child genotypes under assigned phases. These define input semantics. |
| Sequence-resolved recombination map 229–246, Methods on detection using inheritance vectors 2177–2203 | code/inheritance_vectors/viterbi.py powerset, convert_state, create_transition_matrix, create_emission_matrix and viterbi. An inherited vector is a subset of children, complemented on B/D. Weight for d changed memberships is (stay − punishment)^d for d positive, stay otherwise. The original emission distinguishes set equality from disagreement. The workflow pipelines/inheritance-vectors/inhHMM.smk runs per parent. code/inheritance_vectors/viterbi_to_inht_vectors.py get_recombinations differences adjacent sets. The delivered kernel reuses subset states, complement and transition construction, extending the point path to calibrated marginal and interval estimates with varying maps and shared errors. |
| Measuring concordant inheritance of TRs 2467–2479, phasing and parent of origin 2574–2615, Figure 3 at 853–884 | pipelines/tandem-repeats/helpers/consistency.py eval_assignment computes the two ordered diploid residual pairs and chooses the minimum summed distance. get_best_assign enumerates haplotype assignments. The task specializes the distance operation to pure repeats, retains both orders in vectorized form and allows uncertain parental assignments. pipelines/tandem-repeats/helpers/vcf.py get_rec removes the padding base. Input lengths are already unpadded. |
| Calling de novo TRs 2480–2507, sizing, filtering and rates 2508–2549, orthogonal concordance 2616–2651, results 531–563 | The study uses the nearest parental length difference, restricting to the phased parent when available. The simulation labels the actual transmitted copy even in ambiguous cases. The callable mask requires ten reads in each trio member. Count events over twice the number of callable loci for a haplotype rate. Orthogonal spanning-read lengths correspond to reference length plus insertions less deletions. Downstream analysis in pipelines/tandem-repeats/analyze_trs.ipynb and helpers/consistency.py uses inheritance context. External genotypers and validation sequencing are represented by calibrated consensus observations. The Python helpers do not implement the external caller. analyses/Denovo.md and code/rust/src/bin/denovo.rs concern small variants, a separate analysis. |
| Human participants 1877–1882 and reporting summary 3328 | The study obtained consent and IRB approval. This benchmark uses only simulated autosomal data for research evaluation, without individual identifiers, diagnoses or clinical actions. |

The paper compares different technologies and checks G4 transmission, with reduced reliability for short changes and homopolymers. The benchmark models a candidate-enriched panel with known parental lengths, independent chromosome starts, paired measurement error, missing coverage, and uncertain descendant transmission. Its noise distributions, probabilistic scoring and computational constraints are engineering extensions. They are not estimates of population mutation incidence or a reproduction of the entire sequencing pipeline.

## Round 1 extension

The same published sources and operator prefixes were rechecked. The added simulator follows the phase block observations and parent-of-origin context at 2574–2615, two children with G4 evidence at 2480–2487, spanning-read support and trio-specific counting at 2488–2549 and orthogonal measurements at 2616–2651. The per-child rate denominator is two times the number of callable loci in a motif band. Relative phase parity links, marker and read likelihoods, offspring linkage parameters, adversarial missingness and the synthetic risk scale are engineering choices. They do not describe measured study distributions.

## Round 2 extension

I rechecked the published file hashes, the local source revision and the installed operator prefixes. The recombination helper at code/inheritance_vectors/viterbi_to_inht_vectors.py lines 68–129 differences sibling subsets to interpret changes. The public phase-local marker conversion, subset transition and repeat residual routines still use the same source semantics. The simulator distinguishes the flanking crossover map from the canonical homolog actually copied at the core.

* Published lines 229–246 and 2277–2308 discuss short discordant regions, opposing parental homolog matches on successive variants, and the use of a separate recombination map. The single-tract candidate windows, their hazards and noisy pairwise change-of-sharing comparisons are synthetic.
* Figure 3 and text at 888–916 describe recurrent repeat changes, including further expansion in the next generation, and parental germline mosaicism as a possible explanation for shared events. The simulator supplies a nominated signed candidate and a probabilistic parental source. G4 measurements can include another change on the transmitted copy. The family loss scores observable recurrence irrespective of mechanism. No simulated fraction, step distribution or assay accuracy is a study estimate.
* The parental assignment and rate operations still follow the source and methods mapped above. The offspring donor tag, error model, enriched screening probabilities, window spacing and other simulation choices implement a benchmark on synthetic observations. No patient data or real genotypes are used.

## Cohort repair

I rechecked the symlinks, both published hashes and the clean checkout at the revision above. Methods at 2177–2203 and 2277–2308 motivate comparing the backbone with the short core tract. Lines 888–896 and 2480–2507 motivate retaining recurrent changes and spanning support. Lines 2540–2547 define the callable denominator. The deployed operator prefixes and oracle are unchanged from the preceding mapping. The crossed ascertainment conditions, burst periods, cell sizes, probabilities, weighting and cutoffs are benchmark design choices. They describe synthetic panels only.
