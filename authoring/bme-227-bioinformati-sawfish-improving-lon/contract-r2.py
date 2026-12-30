from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('# Diploid structural variation in a nuclear family','# Family structural variation with serial mosaic loss of heterozygosity')
s=s.replace('No mutation or recombination occurs.', 'There is no germline mutation or recombination.').replace('## Two assays on the same chromosomes','''## Serial specimens

All four individuals have germline paths. Child 2 also has three successive tissue specimens (visits 0, 1 and 2). In this simulated referral cohort a mosaic clone may carry a terminal tract of copy-neutral loss of heterozygosity. It still has two chromosome slots. A segmental replacement can change the number of copies of a deletion or duplication carried on them. The inherited genotypes and cis relationships always refer to the original germline.

With probability 0.20 there is no clone. Otherwise the following three draws are independent and uniform, also independent of germline and assay design.

* First affected site K in 0 through n−1.
* Retained parental origin R in {0,1}, where 0 comes from parent 0 and 1 from parent 1.
* Growth course T in {0,1}, with clone fractions rho[T,v] by visit v as follows.

| T | Visit 0 | Visit 1 | Visit 2 |
|---|---:|---:|---:|
| 0 | 0.68 | 0.88 | 0.97 |
| 1 | 0.03 | 0.29 | 0.92 |

A clone cell retains origin R on **both** slots from site K through the last site, even where the alleles happen to agree. There is no reversion, second tract or change of retained origin. Before K its slots have their original origins. This same replacement persists at every visit. Each specimen has normal and clone proportions 1−rho and rho. Without a clone take K=n and rho=0. All specimens for individuals 0, 1 and 3 are entirely normal and use visit 2. This is a retrospective block, with all visits available together.

## Assay records''')
s=s.replace('four groups of four fields in sample order 0 through 3.', 'four groups of four fields in sample order 0 through 3, then four additional counts.').replace('count0 count1   ...','count0 count1   ...   early0 early1 middle0 middle1').replace('first five fields','first six fields').replace('sample split tag','sample visit split tag').replace('sample assignments,','sample and visit assignments,').replace('Neither the counts nor the observed tags are design variables.', 'Counts, bases and tags are observations. All random errors and draws use fresh independent randomness except for the shared variables specified here.')
s=s.replace('Within each sample, number its two chromosomes','Within each individual, number the two germline chromosomes')
s=s.replace('A local bin b in {0,1} refers to chromosome h = b XOR Z(s,i). Given the chromosomes and orientations, depth counts are independent Poisson draws across sites, bins and samples. The mean for count b is','''The same Z(s,i) applies to every visit. A local bin b in {0,1} refers to germline origin h = b XOR Z(s,i), including any extra copies of that origin in the clone. For child 2 at i ≥ K the expected multiplicity M(h) is 1+rho[T,v] for h=R and 1−rho[T,v] for the other origin. Everywhere else both multiplicities are 1. They sum to two.

The four sample groups supply visit 2 counts. The extra pairs supply child 2 counts at visits 0 and 1 in that order. All visits use the same exposure, flip and leakage parameters for that individual and site. Given the family, clone and orientations, depth counts are independent Poisson draws across sites, visits, bins and individuals. Write D(h)=M(h) C(s,h,i). The mean for count b is''').replace(' * C(s,h,i)\n',' * D(h)\n').replace(' * C(s,1−h,i))',' * D(1−h))')
s=s.replace('given the family and orientations','given the family, clone and orientations').replace("sample s and listed sites.","sample s, visit v and listed sites.")
s=s[:s.index('* For a set S')]+'''* A source consists of a cell type c (normal or clone) and a slot a in {0,1}. Its origin H(c,a,i) is a except in clone cells at i ≥ K, where it is R. Its junction branch at i is X(s,H(c,a,i),i).
* For a listed set S, the relative capture weight of (c,a) is the specimen proportion of type c times the product of retention[i] over i in S whose junction branch on this source is 1. The empty product is 1. Retention is a positive ratio in [0.03,2]. The probability of drawing this source is its weight divided by the sum of all four weights.
* With probability split, draw an independent source for each singleton listed site. Otherwise draw one source for the entire listed set and use that same physical slot throughout, even across K. Split is already the probability among sequenced molecules.
* Let j be the last listed site and h=H(c,a,j) for its actual source. The binary tag is h XOR Z(s,j) XOR E, with E an independent bit equal to 1 with probability tag_error in [0,0.5]. This applies to split molecules too and refers to origin before any branch misassignment.
'''+s[s.index('* At each observed site'):]
s=s.replace('four sample records.', 'four sample records plus earlier[visit][bin] for child 2 visits 0 and 1.').replace('The quality of the final predictions is scored against simulated chromosomes, with no target intermediate values.', 'Resolve must also work with supplied support pairs before any Evidence call. Neither method may rely on state from other calls.')
s=s.replace('then all genotype triples and finally all cis probabilities.', 'then all genotype triples, all cis probabilities and finally n rows of eight mosaic values flattened in site order.').replace('All probabilities must be finite and in [0,1], including unscored pairs.', '''All probabilities must be finite and in [0,1], including unscored pairs.
* At site i the first four entries of mosaic[i] are the probabilities A[j] of i ≥ K and j=2T+R, in increasing j. The remaining mass 1−sum(A) means no tract at this site. Only the first n rows are used.
* The next four entries B[j] are signed joint contrasts. Each estimates the conditional expectation given all data of

      1{i ≥ K and 2T+R=j} * (X(2,R,i) − X(2,1−R,i)).

  This equals the joint probability of this state and a germline heterozygote retaining alt minus that of this state and a germline heterozygote retaining ref. A homozygote contributes zero.
* All contrasts must be finite. At each site sum(A) ≤ 1+1e−6, abs(B[j]) ≤ A[j]+1e−6 for each j, and sum(abs(B)) ≤ genotype[2*n+i][1]+1e−6. Each A[j] may decrease by at most 1e−6 between consecutive sites. The four masses must individually lie in [0,1].''')
s=s.replace('All four losses', '''* Tract is the mean over sites of the sum of five squared probability errors. The predictions are A[0..3] and 1−sum(A). The one-hot target is the actual active state 2T+R, or the fifth category before K or in the absence of a clone.
* Shift is the mean over all site-visit pairs of the squared error in child 2's change in alternate junction fraction relative to germline, before capture. Prediction is 0.5 times the sum over j of rho[floor(j/2),v] B[j]. Truth is zero before K or without a clone, otherwise 0.5 rho[T,v] (X(2,R,i) − X(2,1−R,i)). Each site contributes once to Tract and three times to Shift.

All six losses''')
s=s[:s.index('## Execution')]+'''## Interface probes and execution

The isolated method tests require valid shapes and ranges. Empty noise must give an empty vector. For the following diagnostic points all support thresholds are strict.

* Full length exact reads of two 8-base templates differing by one substitution, alias, substitution and gap all 0.02, require support above 0.70 for the matching branch. With alias 0.98 the exact reference read must give above 0.70 to the alternate branch.
* For templates AAAACCCCGGGG and TTTTCCCCGGGG, alias and substitution 0.01 and gap 0.01, exact left five bases require matching support above 0.80. The shared right eight require reference support within strictly less than 0.05 of 0.5. A left-five reference with one A deleted and gap 0.30 requires reference support above 0.80.
* Direct Resolve uses three sites at frequency 0.5, deletions, unit retention, zero depth exposure, counts, leakage and flips. Each individual has four intact full-panel molecules at visit 2 with tag 0 and tag_error 0.5. With every support pair (0.99,0.01) the mean reported probability of genotype 0 across all individuals and sites must exceed 0.70. Reversing the pairs requires the same for genotype 2.

The verifier builds the caller and a separate method probe with 80 s per build. The probe has 30 s. The verifier runs 24 additional valid boundary blocks twice with a 60 s timeout per invocation. These require valid output and byte-identical replay and do not enter the losses. The scored invocation passes 20,000 blocks (5,000 per group) to one caller process with a 470 s timeout. Each execution has a 1,400 MiB address-space limit and a 192 MiB output file limit. The caller runs in a separate directory with only the executable. It must exit successfully and emit exactly one line per block. Total verifier budget is 600 s. Use at most two CPU threads. No accelerator is available. The supplied smoke check tests only the interface.
'''
p.write_text(s)
