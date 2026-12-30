# Provenance & Stage 0 Strong-Fit Gate Record

## Task Metadata
- **Task ID**: `bme-162-naturecommun-rbm20-isoform-regulat`
- **Subdomain**: `T05_CSB` (`Theme 5: Systems, Computational and Synthetic Biology`)
- **Stage 0 Verdict**: **BLOCKED (`SKIP_NON_FIT`)**

## Paper Grounding
- **Title**: *RBM20 isoform regulation by independent transcription start sites adapts alternative splicing in development and disease*
- **Authors**: Michael H. Radke, Victor Badillo Lisakowski, Stefan Meinke, Thiago Britto-Borges, Valentin Schneider-Lunitz, Oliver Hummel, Sebastiaan van Heesch, Jorge Ruiz Orera, Norbert Hubner, Henk Granzier, Christoph Dieterich, Michael Gotthardt
- **Venue**: *Nature Communications* (2026) 17:4607
- **DOI**: `10.1038/s41467-026-73230-w`
- **Paper URL**: `https://edoc.mdc-berlin.de/id/eprint/26539/1/26539oa.pdf`
- **Authors' Actual Code Availability** (`paper.txt` lines 2256–2258): `https://github.com/MitchGotthardt/GotthardtLab/tree/main`

## Prefetched Upstream Repo Grounding
- **Prefetched Repo URL**: `https://github.com/freebayes/freebayes`
- **Pinned Commit SHA**: `fdf7eee643767688c11015c17126732aca1a69f6` (`Fix build (#851)`)

## Paper Sections ↔ Upstream Repo Mapping (Audit Result: Mismatch & Non-Fit)
1. **Paper Core Content (Results, Figs. 1–7, Tables 1–2, Methods)**:
   - Experimental molecular cardiology study characterizing an alternative transcription start site (exon 1B and minor exon 1A) in *RBM20* using RBM20-lacZ knock-in and RRM-KO mice (genotyping PCR, X-gal histology, Western blot, titin VAGE gel, 5′ RACE, RT-qPCR, confocal IF, HEK293 transfection, echocardiography, catheter PV loops).
   - Transcriptomic/bioinformatics analyses (Methods, pp. 13–14) exclusively invoke standard off-the-shelf third-party tools: `fastp` (v0.23.2), `STAR` (v2.7.8a / v2.7.3a), `Salmon` (v1.10.1), `tximport` (v1.30.0), `Ribo-seQC` (v0.99.0), `DESeq2` (v1.42.1) + `apeglm`, `AltAnalyze` (v2.1.4.3), `LeafCutter` (v0.2.9), `MIAOKUI/PSI`, `rMATS-turbo` (v4.3.0), `clusterProfiler` (v4.10.1), `Cytoscape`/`ClueGO`, `JASPAR`, `ChIP-Atlas`, `freebayes` (v1.3.9), `samtools`/`bcftools`, `VariantAnnotation`, `tidyverse`, and standard statistical tests (t-test, ANOVA/Tukey, Kruskal-Wallis/Dunn, linear regression in Fig. 6d).
   - The paper introduces **no novel computational algorithm, mathematical model, physical operator, or BME software engine**.
2. **Upstream Repo (`freebayes/freebayes`, SHA `fdf7eee643767688c11015c17126732aca1a69f6`)**:
   - **Scraper mismatch**: `freebayes` is an unrelated 2012 third-party C++ Bayesian haplotype variant caller (Garrison & Marth, 2012, Ref. 65), cited only in one Methods sentence (`paper.txt` lines 2274–2280) for calling promoter SNPs on human RNA-seq BAMs over two 2.1 kb windows on chr10 prior to linear regression in R (Fig. 6d). The authors' actual repository (`MitchGotthardt/GotthardtLab`) was not prefetched.
   - **Incomplete offline build tree**: Required git submodules `contrib/fastahack` and `contrib/smithwaterman` are uninitialized empty directories in the prefetched clone, and `bmebench-base-compbio-gpu:arm64` does not include `meson`, `libhts-dev`, `libvcflib-dev`, `libfastahack-dev`, `libsmithwaterman-dev`, `libwfa2-dev`, or `libtabixpp-dev`.

## Stage 0 Strong-Fit Gate Decision
Stopped immediately without force-fitting:
- Cannot place both the paper's core mechanism and the official upstream repo on the critical execution path (LAW 3), because the paper has no novel computational/physical engine and the prefetched repo (`freebayes/freebayes`) is a third-party dependency scraped from Methods rather than the authors' repository (and has uninitialized submodules/missing C++ build deps offline).
