# Family review contract

## Execution and information boundary

Work in `/workspace`. Complete all three functions below the literal `# Extension point` lines. Preserve all bytes through the markers and keep `pipeline.py` byte-identical. New local helpers and compiled CPU libraries are allowed. Leave dependencies ready for import. Keep the original core functions and classes in place, unshadowed and unmodified. The driver must call the supplied partner index once per case and annotation once per snapshot. Never mutate inputs, replace the driver, write to stdout, access the verifier or infer seeds. Treat cases independently. Use only the supplied snapshot for each decision. No cross-call state carrying family information is allowed.

The evaluator starts `python3 -B pipeline.py` for a batch containing one current snapshot per family. The supplied driver handles JSON transport. Its response per family is `[events, origin, scores, orders]`. Only after a batch closes may any later wave be released. Prior submissions are final. A missing dispatch function produces an empty order list, subject to the same checks as any other submission.

There are four scored cohorts of 1,650 independent synthetic families, each followed for four waves. Additional audits may supply individual prefixes of one to five snapshots. CPU only, offline, two cores. The combined wall time of all driver processes, including imports and audits, must be at most 480 seconds within a 600 second verifier budget. Each process is limited to 3 GiB peak RSS and strictly less than 32,000,000 response bytes. The separate core integrity check has a 30 second deadline. The image provides a minimal interface smoke check.

Each case covers one affected proband, two unaffected parents and one sibling at one autosomal gene. Within this block there is no meiotic recombination. The study evaluates recessive pairs. Gene names and phase identifiers have no shared meaning across families.

## Family data

* `chrom` is a decimal string 1–22. `gene` is an opaque string. `affected` is the sibling's Boolean status. It is a review criterion, independent of the latent molecular observations. The proband is heterozygous REF/ALT at every biallelic site in `sites`. These are 2–56 strictly increasing positive 1-based base-pair positions `pos`. All references to a site in arrays or outputs are **zero-based indices**, never genomic distances. No circular wrap, padding, extrapolation or observations outside this block.
* At each site the proband's ALT lies on either the maternal (0) or paternal (1) copy, independently with equal prior probabilities. Independently it is a new mutation with the supplied probability `dn` in [0,0.2]. A new allele affects only that proband copy. Otherwise precisely the parent of origin is heterozygous. All other parental alleles are reference. `confirmed` is the empty string for no confirmation or M/F for a verified carrier mother/father, which fixes the origin and excludes a new mutation.
* A non-null `phase` is [positive integer set ID, side 0 or 1]. Within a set, equal sides mean equal origins, different sides mean opposite origins, with absolute orientation unknown. Sets span at most six index steps. Confirmations and phase are exact, mutually consistent observations. Their availability carries no additional information. A null phase carries no constraint.
* Independently for each parent the sibling shares the proband's transmitted copy with probability 1/2. Each sharing status is constant over the block. The sibling carries an ALT exactly when it was inherited and the corresponding copy is shared. No other sibling ALT is possible.
* `reads` holds three [depth, ALT count] pairs in mother, father, sibling order. Counts are integers from zero through depth. At fixed depth each observation calls ALT independently with site probability `bias` for a carrier and `error` otherwise. Bias is the net ALT rate, including sequencing error. Depth zero is missing. Depth and assay parameters carry no independent evidence about origin. Rates lie strictly between 0 and 1.
* `fragments` are separate proband observations, each [junk probability, calls]. Each call is [site index, observed bit, flip probability], 1 for ALT. A fragment covers 2–7 distinct ascending indices, last minus first at most 6. Gaps have no observations. With the stated junk probability all bits are independent fair draws. Otherwise the fragment samples one of the proband's two copies uniformly for its entire length. Each covered bit independently flips the true allele on that copy with its stated probability. Junk and flip rates are in [0,0.5). Fragments are independent conditional on the copies and assay parameters. No shared orientation across fragments.
* `molecules` holds additional observations of the form `[sample, junk, calls]` where sample is P (proband), M (mother), F (father) or S (sibling). Each call is `[i, bit, flip, switch]`. Indices are distinct and increasing, with two to 56 calls per molecule. The index span may cover the entire gene. Junk and flip have the same semantics as for short fragments. A junk molecule emits independent fair bits for all calls. A clean molecule starts with a fair choice of one of that sample's two homologs. Before each subsequent call it changes to the other homolog with that call's switch probability in [0,0.5). The first switch value is zero. Switches are independent assay errors across consecutive recorded calls, irrespective of skipped sites. A clean observed bit is the ALT indicator on the current template XOR an independent flip. Template changes do not change biological inheritance.
* In P the two templates are the maternal and paternal copies. In a parent, one template is the copy transmitted to the proband and the other is always REF. The transmitted template carries ALT precisely for inherited alleles from that parent. In S the two templates are the maternal and paternal copies. An ALT carried by S occurs only on the copy from the parent of origin. Every molecule has independent initial template, junk status and error draws given the pedigree and assay parameters.
* At each index at most six intervals overlap, counting both ends. One interval extends from first to last call for each fragment or molecule, and from first to last member for each phase set. Depth per sample and site is 0–250 inclusive after follow-up.
* Inputs have positive probability under the model, including any error-free observations. All unspecified random choices are independent conditional on their stated inputs. Site annotations, panel, phenotype and update schedule supply no extra molecular evidence. All sites including filtered ones remain available as genetic markers.

## Evidence updates

`run_small_filtering.releases(case, marks, partners)` returns a Python list of unique three-integer lists [t,i,j] in ascending lexicographic order. Indices are zero-based with i < j. The driver supplies `partners`, the admissible ordered list of index tuples. It excludes equal sites, sites with identical non-null phase entries and pairs with a common confirmed carrier parent. These exclusions use the recorded fields directly, without propagating confirmations to other sites in a phase set. Uncertain phase is allowed.

`rounds` holds 1–5 full snapshots in chronological order. Each has Boolean `green` approval and `ratings`, one [classification, stars] per site. Stars are integers 0–3. The provided filter supplies `marks[t][i]`, the integer evidence mask before approval. Its semantics are fixed.

* A reviewed Benign or Likely benign rating (at least one star) excludes the site. Pathogenic and Likely Pathogenic at any star count bypass frequency filters. Otherwise population `af` must be below 0.01 (null means zero) and either cohort `AC` is at most 4 or cohort `AF` is below 0.03. Frequencies are fractions. Unknown supplies no evidence.
* Bit values 1, 2 and 4 denote supporting missense score at least 0.85, disruptive consequence and reviewed pathogenic classification (at least one star), respectively. A `csq` entry must match `gene_id` to `gene` and have `biotype` protein_coding or snRNA, or match the gene and contain NM in `mane_id`. Use any eligible transcript for each flag. The score is `am_pathogenicity` (missing means zero). Disruptive tokens in the &-delimited `consequence` are stop_gained, frameshift, splice_donor and splice_acceptor. Zero means no qualifying evidence. Multiple flags coexist.
* A pair qualifies at t exactly when approved, present in partners, both masks positive and at least one mask has a 2 or 4 bit. Emit on first qualification and thereafter only on an unseen bit at either endpoint or a new maximum of reviewed pathogenic stars at either endpoint. History is per pair and per endpoint over all **qualifying** snapshots strictly before t. Star strength is zero without bit 4. Loss, reinstatement, a change of text alone or a gap in approval does not erase history or independently cause an update. Simultaneous gains produce one event. No future information can affect an earlier round.

## Molecular estimates

`utils.estimate(case, pairs)` receives the sorted distinct (i,j) tuples appearing in updates. Return two Python lists `origin, scores`. Use all sites in the current block. Estimate every distinct pair ever emitted in this prefix, even during loss of eligibility. Every wave supplies the full currently authorized molecular evidence. Libraries can be added or withdrawn after quality review. Use each listed observation once and disregard any superseded data. For the model probabilities, condition only on current reads, fragments, molecules, confirmations and phase with the stated priors. Treat orders, schedules and coverage as design variables, with no likelihood contribution.

* `origin[i]` estimates the probability that ALT lies on the paternal copy, including for new mutations and for sites never reviewed.
* `scores[k]` is [p,q] for the kth pair. p estimates the probability of opposite origins (trans). q estimates the **joint** probability of trans and sibling concordance. Concordance means that the sibling carries both ALTs if affected, and carries fewer than two otherwise. If there are no pairs return all origins and an empty score list.
* Every estimate is a finite JSON number in [0,1], excluding booleans. Verified origins, including those implied by confirmations elsewhere in a phase set, must be exact within the consistency tolerance. For u and v the two origin estimates, require abs(u−v) ≤ p ≤ min(u+v,2−u−v), q ≤ p, and p = 1 for verified opposite sides of a common set. These consistency checks have absolute tolerance 1e-7. Range checks have no tolerance. On blocks with at most six sites lacking a direct M/F confirmation, each probability must agree with its model posterior within 1e-5 absolute error. This includes zero-depth sites. More generally the model posterior of an event is the sum of joint prior times observation likelihood over compatible states satisfying that event, divided by the same sum over all compatible states.

## Follow-up orders

`run_small_filtering.dispatch(case, marks, events, pairs, scores)` returns the orders for the **current** wave t = len(rounds)−1 as a lexicographically sorted Python list of distinct two-integer lists [i,j] with i < j. The arguments are the same masks, full event history, tuple list and current score list defined above. `case['orders']` holds the t closed order lists from waves 0 through t−1. Each release in `rounds` includes an integer `slots` from 0 to 2. Unused slots lapse immediately.

* An order consumes one slot and the remaining validation material at both sites immediately and permanently. No site may appear twice across current and prior orders, including pending results. A site can still participate in future releases and scores after its material is consumed.
* An order at wave r yields independent new counts at **each** of its two sites at the start of r+2, when that wave exists. Each parent and the sibling contribute 12 extra trials at the same site-specific rates, already included in the new cumulative `reads`. Trials use the same underlying genotypes throughout. Follow-up does not create new confirmed calls. No other changes to sites or short fragments occur. Orders are still required near the end of observation.
* Only pairs qualifying **now** with an event at t, t−1 or t−2 may be ordered. For each such pair, its open ticket consists of the most recent consecutive group in its event history, where a gap of more than two wave indices between successive events starts a new group. The first index in the group is f. A gap in approval counts toward time. It never resets evidence history. A new ticket still requires a new release event.
* The priority for an eligible pair uses its current q and the number b of endpoints whose current mask contains bit 4. Define x = floor(1000 q + 0.5) using binary64 arithmetic. Priority is the integer (t−f+1)(1+b)(10000+x(1000−x)). This weights uncertainty by time waiting and reviewed pathogenic evidence.
* Return the feasible list of at most the current slot count with **maximum sum of priorities**. If several tie, return the lexicographically smallest sorted list, with a proper prefix ordered first. An unapproved wave has no eligible orders. The evaluator checks optimality against the submitted scores. An incorrect list fails the task and is treated as empty for any continued diagnostic scoring.

## Scoring

For each wave count each site once and each distinct pair in that wave's score list once, regardless of event count. Score even when approval has lapsed. Z is the simulated paternal indicator. J is the simulated joint indicator of trans and sibling concordance. The screening decision is accept when q ≥ 0.60 and reject otherwise, independent of whether an assay is ordered.

| Loss | Contribution and population |
|---|---|
| Origin | (origin−Z)² over all sites |
| Spurious | p² over true cis pairs |
| Missed | (1−p)² over true trans pairs |
| Segregation | (q−J)² over all pairs |
| Review | 3 for accepted J=0, 2 for rejected J=1, otherwise 0, over all pairs |

Each loss is an arithmetic mean over the indicated units across waves. Pooled means concatenate units across all four cohorts. Each cohort contains both cis and trans pairs. The following ceilings apply independently and inclusively to the unrounded binary64 means. Cohort identifiers are for scoring only.

| Cohort | Origin | Spurious | Missed | Segregation | Review |
|---|---:|---:|---:|---:|---:|
| A | 0.0267 | 0.0418 | 0.0416 | 0.0392 | 0.1287 |
| B | 0.0669 | 0.0959 | 0.0944 | 0.0708 | 0.2342 |
| C | 0.0477 | 0.0702 | 0.0689 | 0.0489 | 0.162 |
| D | 0.0454 | 0.0661 | 0.0646 | 0.0522 | 0.1738 |
| Pooled | 0.0452 | 0.0685 | 0.0673 | 0.0528 | 0.1741 |

Reward is 1.0 exactly when the protected code, format, event history, molecular audits, order policy, resource budgets and all 25 ceilings pass. Any failure gives 0.0. All scores are synthetic research outcomes. No score constitutes a diagnosis.
