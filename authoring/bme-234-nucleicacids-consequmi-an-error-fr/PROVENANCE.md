# Private grounding record

## Citation and scope

Adam M. Zahm, Caleb W. Cranney, Alexa N. Gormick, Kathleen E. Rondem, Benjamin Schmitz, Samuel R. Himes and Justin G. English. “ConSeqUMI, an error-free nanopore sequencing pipeline to identify and extract individual nucleic acid molecules from heterogeneous samples.” Nucleic Acids Research (2025). DOI 10.1093/nar/gkaf1304. Bibliographic fields follow the provided seed. The source for page and line references is the supplied full text, the April 6, 2025 bioRxiv version, DOI 10.1101/2025.04.03.647077, https://www.biorxiv.org/content/biorxiv/early/2025/04/06/2025.04.03.647077.full.pdf . The paper is linked here only.

The seed repository is https://github.com/nanoporetech/medaka at 31e396157d6eceb0289879ca499bdb6235eefa75. Confirmed HEAD and origin locally. This is the official implementation of **one engine explicitly used in the paper**. The paper identifies JGEnglishLab separately as the source for ConSeqUMI (lines 150–153, 361, 750–753). The seed checkout does not contain that outer workflow. The fit is to the read-depth benchmarking method and the called engine. No claim of reproducing the full pipeline, the trained model or the paper's measured accuracy.

## Method map

There are no numbered equations for the relevant algorithms. The following are the actual prose operators and locations in paper.txt.

| Section and lines | Operator or observation | Code correspondence |
|---|---|---|
| Materials and Methods, Novel Programs, lines 81–118 and Results, lines 344–371 | Strand orientation, linked end-index clustering, bin intersection and exclusion of shared-end chimeras precede the audit. | Outside the engine. Input begins at one aligned read bin. The benchmark uses genomic windows as empirical stress proxies, with no assertion that these reads carry molecular tags. |
| De novo consensus sequence generation, lines 119–136 | The moving 10-base context in a 20-base window yields a preliminary sequence, also used as the draft for Medaka. Iterative discrepancy correction is an alternative branch. | We use the existing draft-aligned coordinate frames from medaka/test/data/tandem/test.bam. The alternative correction branch is outside this task. |
| Nanopore sequence data processing, lines 189–196, Comparing read accuracy, lines 223–227 | Aligned evidence, strand, indels and consensus under different read chemistries. | src/medaka_counts.h lines 19–22 sets acgtACGTdD. medaka/features.py CountsFeatureEncoder._post_process_pileup lines 927–991 yields environment/features.py. Minor positions inherit major depth and acquire missing deletion counts by orientation. Numeric constants and a simple sample record replace the FFI and package dependencies. |
| Same consensus branch and Results lines 351–359 | Turn each subcluster and the full bin into sequence calls. | medaka/labels.py BaseLabelScheme.symbols and _phred, HaploidLabelScheme.decode_consensus lines 1053–1085 become environment/labels.py. The decoder retains gaps for uncertainty accounting. The task's strand-support projection replaces model inference. Both named model archives in the checkout are small LFS pointers. No download or neural approximation of those weights is required. |
| De novo consensus sequence generation, lines 137–149, plasmid benchmark lines 208–212, Results lines 414–423 and 448–463, Figs. S2 and S3 | Increasing subcluster depth, repeated sampling, whole-sequence Levenshtein distance to full-cluster consensus, zero-distance fractions and length-changing errors. The study used 50 trials at individual depths up to 30 in one setting and reported different convergence between methods. | tests/hidden_suite.py supplies nested resamples. environment/pipeline.py packs all prefixes and full-bin evidence through the upstream encoder and decoder. solution/align.cpp and tests/ref_lev.cpp implement independent global distance operators. Confidence weighting, adjacent-depth comparisons and constrained subset selection are new engineering requirements for compression of those observations. |
| Results, lines 475–486 and 521–526, Figs. 3–6, Discussion lines 728–749 | Heterogeneous templates, amplification errors, long indels, sampling bias and limited interpretation of agreement. | Length and uncertainty are separate scoring axes. The benchmark targets reproducibility only. No clinical decision limits, recommendations or sample reconstruction are inferred. |

## Data, license and fit

The source for hidden aligned observations is the bundled HG002 chr20 nanopore BAM and test.bed in medaka/test/data/tandem. The BAM header documents a nanopore basecalling run. extract.py retains spanning primary alignments from ten loci and projects the CIGAR operations into local major and minor columns. It drops names, headers, original absolute coordinates, tags and quality strings. Each tile uses at most 48 reads over 800 major sites, with insertions included. Deployment contains only the small derived arrays. No external dataset, clinical sample, wet-lab procedure or trained weights are required. Two all- or nearly all-deletion regions were excluded. The one public interface fixture is synthetic format data.

The upstream Oxford Nanopore Technologies PLC Public License v2.0 is included verbatim. See in particular §§1.10–1.11, 2.1, 2.3 and 3.1–3.4 for the restrictions to research purposes and Nanopore Data, source distribution and notices. This design uses the repository's own nanopore observations for evaluation. Keep that use scope and the license with the code.

Reference checksums below are SHA-256.

```
d32e2761b02fff4f4e146f3cb2a0483729e62f2230666bbec54f3dc1fea796e6  paper.pdf
5677aad16ac557b9c43d802b8ce99492aea469b1ad61866766c5b4984379b963  paper.txt
3dd9e3290aed70f08f7a00ae15ed2e82a4ec2e187466a51b218872063748b12f  upstream-repo/medaka/features.py
9a19529f874b82ab098db21898bfddfd2d5fde936b286dcbd373383de4b39f4a  upstream-repo/medaka/labels.py
f2f4169983ae2e9069dbbeb350a1d78085597c78df2702818c71dd109664e9b1  upstream-repo/medaka/test/data/tandem/test.bed
7bd4433c4df267e10c01dbca7893f216f6940da021712ff8afc62edc64283455  upstream-repo/medaka/test/data/tandem/test.bam
388749296644ff018d61657307737735d6dfe068a41caf75d322368aec6ae57d  upstream-repo/LICENSE
3d43fbdef6951a68d17b81704b2ecc3971a44ab1a670f9f279f7565601572e94  tests/tiles.npz
```

## Round 1 engineering extension

The real input arrays, upstream extracts, read-depth audit and reference scope above remain unchanged. The paired endpoint sampling, acquisition shifts, uninterrupted and stopped replays, read conservation and irreversible archival budgets are benchmark additions. The acquisition regimes simulate different sampling orders on empirical read observations. They are not measured clinical protocols. The sole change to the packing code passes the existing permutations to the decoder instance. No external data, new consensus model, or reconstruction of molecular tags is involved.
