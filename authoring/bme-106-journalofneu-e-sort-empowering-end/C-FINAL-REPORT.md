# Role C final adjudication

**Finalized · sol62-medium-unsolved-0of1 · round 0.** Retained the prior Role C quality score of 100. CPU only. No repair warranted.

## Execution and failure

Harbor job `bme-sol-bme-106-journalofneu-e-s-r0-a1-1798575820`, trial `fKoegVX`, ran gpt-6.2-sol at medium effort. The trial log contains image inspection and endpoint discovery warnings. Neither interrupted execution. The result has a null exception and reward 0.0. Agent logs show 34 completed shell commands (68 start and completion records), edits to both modules, synthetic tests and successful final smoke and decoder checks. A missing optional grep utility and scratch script errors did not block grading. No infrastructure failure affected the result.

The solver passed 7 of 12 sessions and failed pooling. It matched 4,429 of 4,440 spikes, including 1,205 of 1,211 overlap members. Its 216 unmatched detections out of 4,645 gave **4.6502% false discovery**, above the published 1.65% pooled limit. Sessions 4, 8, 9, 10 and 11 exceeded 4% under differential motion, transients or changing noise. Session 9 also failed event set error. The contract discloses these conditions and all limits.

Recomputed all six metrics and checked pooled sums and failure lists from all three verifier receipts. Matching, refractory spacing and inclusive limits agree with the contract. Native oracle ypWfwAH passed 13/13 for 1.0 and nop ZTU7uri passed 0/13 for 0.0. Both completed without exceptions.

## Grounding and anonymity

[PubMed](https://pubmed.ncbi.nlm.nih.gov/41022118/) confirms Journal of Neural Engineering 22(5), 17 October 2025, DOI 10.1088/1741-2552/ae0d33. The linked full text is the December 2024 preprint of that article (11 PDF pages, 28,243 text characters). Its code footnote matches the official upstream origin at commit b43a00120fd13cb30835b82ad5c52f5b376e3075. PROVENANCE.md maps §§3–4 and Eq. (1) to the dataset, model, training and evaluation code. The reduced CPU implementation retains temporal and spatial filtering and triangular decoding on synthetic recordings.

Scanned all 18 task files. No paper identifiers, source links, listed personal or host identifiers, shared paths or domestic mirrors were found. The only URLs are generic FSF/GNU links in the byte-identical upstream GPL license. They do not identify the paper or repository.
