# Family review contract

## Execution

The working directory is `/workspace`. Complete the code **below** each literal `# Extension point` line, retaining both markers and all bytes through them. Keep `pipeline.py` byte-identical. New local helpers and compiled CPU libraries are allowed. Leave dependencies ready for import. The evaluator invokes `python3 -B pipeline.py` once per cohort. Its JSON batch transport is supplied. Do not replace the driver, change core functions, alter inputs, inspect the verifier or infer the generator seed. Treat families independently. Do not print to stdout. The full batch response must be under 32,000,000 bytes. CPU only, 2 cores, 3 GiB maximum total working memory. The ten cohorts together have a 540 s execution deadline inside the 600 s verifier budget.

Each scored cohort has 1,760 independent, enriched synthetic family blocks. Input to each extension is a Python dictionary for one affected proband, two unaffected parents and one sibling at one autosomal gene. The study evaluates recessive pairs, with no recombination within a block. Families, variants and phase identifiers have no shared state across blocks. Separate small batches check boundary conditions and causal updates. The supplied smoke case is smaller.

## Family data

* `chrom` is a decimal string 1–22. `gene` is an opaque string. `affected` is the sibling's Boolean status. It is a review criterion, independent of the latent molecular observations. The proband is heterozygous REF/ALT at every biallelic site in `sites`. These are 2–56 strictly increasing positive 1-based base-pair positions `pos`. All references to a site in arrays or outputs are **zero-based indices**, never genomic distances. No circular wrap, padding, extrapolation or observations outside this block.
* At each site the proband's ALT lies on either the maternal (0) or paternal (1) copy, independently with equal prior probabilities. Independently it is a new mutation with the supplied probability `dn` in [0,0.2]. A new allele affects only that proband copy. Otherwise precisely the parent of origin is heterozygous. All other parental alleles are reference. `confirmed` is the empty string for no confirmation or M/F for a verified carrier mother/father, which fixes the origin and excludes a new mutation.
* A non-null `phase` is [positive integer set ID, side 0 or 1]. Within a set, equal sides mean equal origins, different sides mean opposite origins, with absolute orientation unknown. Sets span at most six index steps. Confirmations and phase are exact, mutually consistent observations. Their availability carries no additional information. A null phase carries no constraint.
* Independently for each parent the sibling shares the proband's transmitted copy with probability 1/2. Each sharing status is constant over the block. The sibling carries an ALT exactly when it was inherited and the corresponding copy is shared. No other sibling ALT is possible.
* `reads` holds three [depth, ALT count] pairs in mother, father, sibling order. Counts are integers from zero through depth. At fixed depth each observation calls ALT independently with site probability `bias` for a carrier and `error` otherwise. Bias is the net ALT rate, including sequencing error. Depth zero is missing. Depth and assay parameters carry no independent evidence about origin. Rates lie strictly between 0 and 1.
* `fragments` are separate proband observations, each [junk probability, calls]. Each call is [site index, observed bit, flip probability], 1 for ALT. A fragment covers 2–7 distinct ascending indices, last minus first at most 6. Gaps have no observations. With the stated junk probability all bits are independent fair draws. Otherwise the fragment samples one of the proband's two copies uniformly for its entire length. Each covered bit independently flips the true allele on that copy with its stated probability. Junk and flip rates are in [0,0.5). Fragments are independent conditional on the copies and assay parameters. No shared orientation across fragments.
* Inputs have positive probability under the model, including any error-free observations. All unspecified random choices are independent conditional on their stated inputs. Site annotations, panel, phenotype and update schedule supply no extra molecular evidence. All sites including filtered ones remain available as genetic markers.

## Evidence updates

`run_small_filtering.releases(case, marks, partners)` returns a Python list of unique three-integer lists [t,i,j] in ascending lexicographic order. Indices are zero-based with i < j. The driver supplies `partners`, the admissible ordered list of index tuples. It excludes equal sites, sites with identical non-null phase entries and pairs with a common confirmed carrier parent. These exclusions use the recorded fields directly, without propagating confirmations to other sites in a phase set. Uncertain phase is allowed.

`rounds` holds 1–5 full snapshots in chronological order. Each has Boolean `green` approval and `ratings`, one [classification, stars] per site. Stars are integers 0–3. The provided filter supplies `marks[t][i]`, the integer evidence mask before approval. Its semantics are fixed.

* A reviewed Benign or Likely benign rating (at least one star) excludes the site. Pathogenic and Likely Pathogenic at any star count bypass frequency filters. Otherwise population `af` must be below 0.01 (null means zero) and either cohort `AC` is at most 4 or cohort `AF` is below 0.03. Frequencies are fractions. Unknown supplies no evidence.
* Bit values 1, 2 and 4 denote supporting missense score at least 0.85, disruptive consequence and reviewed pathogenic classification (at least one star), respectively. Eligible `csq` transcripts and exact disruptive tokens are defined by the supplied annotation functions. Zero means no qualifying evidence. Multiple flags coexist.
* A pair qualifies at t exactly when approved, present in partners, both masks positive and at least one mask has a 2 or 4 bit. Emit on first qualification and thereafter only on an unseen bit at either endpoint or a new maximum of reviewed pathogenic stars at either endpoint. History is per pair and per endpoint over all **qualifying** snapshots strictly before t. Star strength is zero without bit 4. Loss, reinstatement, a change of text alone or a gap in approval does not erase history or independently cause an update. Simultaneous gains produce one event. No future information can affect an earlier round.

## Molecular estimates

`utils.estimate(case, pairs)` receives the sorted distinct (i,j) tuples appearing in updates. Return two Python lists `origin, scores`. Use the whole block's static observations. There is no time dependence in the sequencing evidence.

* `origin[i]` estimates the probability that ALT lies on the paternal copy, including for new mutations and for sites never reviewed.
* `scores[k]` is [p,q] for the kth pair. p estimates the probability of opposite origins (trans). q estimates the **joint** probability of trans and sibling concordance. Concordance means that the sibling carries both ALTs if affected, and carries fewer than two otherwise. If there are no pairs return all origins and an empty score list.
* Every estimate is a finite JSON number in [0,1], excluding booleans. Verified origins must be exact. For u and v the two origin estimates, require abs(u−v) ≤ p ≤ min(u+v,2−u−v), q ≤ p, and p = 1 for verified opposite sides of a common set. These consistency checks have absolute tolerance 1e-7. Range checks have no tolerance. On two-site blocks without reads, fragments, phase sets or confirmations, each reported probability must agree with its model probability within 1e-4 absolute error.

## Scoring

The verifier retains the simulated copy assignments and sibling genotypes. Each site counts once for origin. Each distinct updated pair counts once for all other metrics regardless of update count. Let Z be the actual paternal indicator and J the actual trans-and-concordant indicator. The queue accepts q ≥ 0.60 including equality. Metrics are arithmetic means over the indicated units. Pooled means concatenate units from all ten cohorts. Every cohort has both cis and trans pairs. All ceilings are inclusive, using unrounded binary64 values.

| Loss | Contribution and denominator population | Pooled ceiling | Maximum cohort mean |
|---|---|---:|---:|
| Origin | (origin−Z)² over all sites | 0.0375 | 0.0545 |
| Spurious trans | p² over true cis pairs | 0.062 | 0.084 |
| Missed trans | (1−p)² over true trans pairs | 0.061 | 0.083 |
| Family segregation | (q−J)² over all pairs | 0.048 | 0.0865 |
| Review cost | 3 for accepted J=0, 2 for rejected J=1, else 0, over all pairs | 0.161 | 0.289 |

Reward is 1.0 exactly when the protected files, response format, update history, consistency checks and every pooled and cohort limit pass within budget. Any failure gives 0.0. These are screening events in a synthetic study. No score is a clinical diagnosis.
