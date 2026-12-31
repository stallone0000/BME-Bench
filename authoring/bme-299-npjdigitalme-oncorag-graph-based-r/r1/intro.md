# Round 1 Role A verification

This task tests evidence retrieval in a synthetic molecular pathology archive. The extension leaves the graph, score and submission interface intact. Every citable ID comes from graph expansion. The assay review, instrument simulator and scoring limits are benchmark additions and have no validated diagnostic use. See PROVENANCE.md for the paper, official repository, scope and licensing.

## Why the previous strategy fails

The previous solver reconstructed accession overlap from graph diffusion, integrated date offsets and used joint sampling across one-to-one assignments with somatic read likelihoods. It treated each explicit patient assessment as available for release subject to source confidence. A linked assessment can now have too little amplifiable tumor material for release. A block can also be distinguishable through relative assay response when allelic and accession evidence alone are ambiguous.

The original winning module is in a-controls/r0_winner. The private check in r1/check_winner.py recovers the 15,144-byte source just before the final edit from the archived starter and Harbor transcript, then replays the final literal replacements. The result equals the entire preserved module, SHA-256 `6c99a473e51d2b46f233ff25973ecb216e620ad79979d49b9dd7949a5c878fb3`. The installer copies that file unchanged. The trial had reward 1.0. See r1/winner-check.log and the installed digest in the Docker log.

## System boundary and escalation

A chart includes five registered blocks, eight independently permuted paired-gene batches, fourteen low-depth identity loci and a twelve-probe fragment integrity panel. Each run evaluates 6,144 charts, 245,760 report links and 491,520 possible citations. The graph builds sentence, note, date, accession and gene relationships. Typed two-hop expansion supplies the annotated candidates. Residual propagation on the accession graph supplies the affinity matrix. Five core functions match their upstream syntax trees and the license matches byte for byte. See r1/source-check.log.

The hidden model combines clonal variation, noisy purity, beta-binomial read sampling, dropout, batch damage, accession confusion and date offsets with section-specific fragmentation and starting material. A plate has gain, length bias and probe effects. Calibration can jump within a chart. External controls measure these errors imperfectly. Block-specific control profiles persist across sections. Diagnostic target recovery varies by assay and specimen, with missing bulk measurements. The latent tumor fraction affects both identity reads and usable target yield. The verifier constructs gold IDs from physical ownership and latent yield before running the retriever.

The reference estimates plate effects and separates length trends from relative control profiles. It combines those profiles, purity, low-depth marker evidence, diffused context and uncertain dates in iterative assignments over all permutations. It pools section information across likely matches and combines recovery, bulk and length measurements to estimate target sufficiency. It then assigns rows subject to exclusivity and releases each gene selectively. It reads no seeds, hidden labels or regime identifiers. Different errors matter independently. A perfectly attributed sentence can use inadequate material. A wrong-block citation can cite adequate material. Withholding reduces both risks at the cost of recall.

The clinical gates use raw counts pooled across all regimes and the maximum of the twelve raw regime losses separately for each metric. There are no case-mix multipliers. Resource checks retain the two-worker 3 GiB RSS estimate, two CPUs and a 600-second verification timeout. The problem remains retrospective. Input copies isolate the evidence used for scoring from mutation in the submitted method. The smoke check contains only a tiny interface example.

## Verification protocol

The runner builds from the local ARM64 neuro-signal base, uses the requested image tag and thread limits, disables the network and enforces removal on exit. The test script pins each of its two workers to one numerical library thread. In each private container r1/audit.py also checks perfect releases, exhaustive releases, wrong-block rotations and 769 invalid outputs across all regimes. These auxiliary checks do not set the reward. Each scored run invokes tests/test.sh and saves results.json, reward.txt, installed module hash, run.log and a copy of the suite.
