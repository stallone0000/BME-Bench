# Progressive posterior display

An ensemble contains equally weighted candidate histories of the same sampled cells. Each history includes an explicit path for a neutral binary marker, a population curve under which the history was sampled, and a revised curve. A viewer needs a short, progressively loadable list of actual histories. The display can change the influence of each loaded history as the cache grows. Every history must remain visible and no single history may receive more than three times the uniform weight. One list must serve every plot, every date and all three cache sizes.

## Integration and execution

Work in `/workspace`. The editable translation units and their interfaces in namespace `forest` are defined below. See `core/api.h` for types. Local helper headers are allowed. Keep the supplied driver, headers and the population and generic probe implementations byte-identical. The verifier checks these files and compiles the driver and the five named core sources in the Makefile using `g++ -std=c++20 -O3 -ffp-contract=off`. Only the linked functions count. No alternate executables, precomputed test answers, external processes, filesystem access from the submission, network, or changes to the verifier or build environment are allowed. The driver owns all input and output. Return deterministic results and write no extra output.

* `core/ancestral_tree_prober.cpp` provides `make_bundles(tree,groups,root_state)`. Return the branch events for the joint distribution below. Each `Bundle_event{t,adding,target_bundle}` changes that bundle's active branch count by one, up if adding is true and down otherwise. The list may be unordered. Include the ancestral stem. The driver passes the events to the installed generic probe with the revised curve.
* `core/coalescent.cpp` provides `correction(tree,source,target)`. Return the natural log of the revised ancestry density divided by the original ancestry density.
* `core/panel.cpp` provides `select_panel(draws,bundles,probes,first)`. Return exactly `4*first` distinct zero-based draw indices in loading order. Each Draw has `log_ratio` and `joint`, the latter indexed as `bundle*probes + probe_index`. In this function you may set the initially empty vector `forest::display_weights`. Leave it empty for uniform weights or supply 7F finite doubles. Concatenate the three weight vectors in order of increasing cache size k = F, 2F, 4F. Within each vector use the order of the first k returned indices. Each vector must sum to one within 1e−10 and every entry must lie in [0.1/k, 3/k] with absolute tolerance 1e−12. The same weights apply to all features of that prefix. Weights may change between prefixes.

Each of 12 cases runs in a fresh process. Limits are 100 seconds to compile once and 30 seconds per case, with 2 GiB address space and 32 MiB output per process, and 600 seconds total. Execution time within those bounds earns no points. The offline runner uses CPU only. The command `make smoke` checks the interface on one miniature input, outside the scored size range.

## Input and units

The text stream encodes one case using whitespace-separated numbers, in this order. Integers are decimal. Real numbers are finite doubles. Times are in days and increase towards the future. Day zero is arbitrary. All indices start at zero.

1. Six integers `D N G T M F` give draw count, tip count, number of marked tip sets, number of probes, knot count and first cache size. Scored cases have 128–256 draws, 48–128 tips, 5–7 sets, 24–64 probes, 2–12 knots and 6–12 histories in the first cache, with 4F ≤ D.
2. T nondecreasing probe times, then M strictly increasing knot times. Repeated probes count separately. Probes can lie outside the tree or knot span.
3. G groups in label order. Each has an integer size in [2,N] and that many distinct tip indices. Different groups may overlap.
4. For each draw in order, two integers `type root_state`, M source log sizes, M target log sizes, then 2N−1 node records. A node record contains `parent time missing number_of_flips` followed by that many strictly increasing flip times. Time and flip times are real. Parent, missing and count are integers.

Each draw is a rooted, strictly dated binary tree. Tips occupy [0,N), parents have greater indices than children, and only the root has parent −1. Tip identities and dates are shared across draws. All times lie in [−100000,100000]. Both the root state and missing flag are binary. There are 0–256 flips per edge, strictly inside its time interval, with none above the root. Distinct nodes may share a date. Knot log sizes lie in [−10,15]. The effective population size times generation time, denoted by S(t), has units of days. Log sizes are natural logs of its numerical value in days.

Both curves in a draw use the same knots and type. Outside the knots extend the nearest endpoint value. Type 1 assigns the log size at knot j throughout the interval open at knot j−1 and closed at j. Type 2 interpolates the log size linearly between knots. The supplied population API evaluates S and provides integrals of S and of 1/S.

## Biological targets

**Ancestry density.** Condition on the observed sampling times and the labelled genealogy. Going backward in time, every unordered pair of extant branches has instantaneous merger rate 1/S(t). At each internal node the particular two recorded children merge. Use the continuous joint density for these specified mergers and the absence of other mergers between them, conditional on the tips entering at their dates. All branches count here, including those lacking marker observations. There is no density contribution from the ancestral stem, the sampling schedule, marker paths or population parameter priors. At coincident events the interval between events has zero length. Evaluate event rates at the recorded times. Source and target differ only in S.

**Lineage labels.** Mark the most recent common ancestor of each tip set in each full tree. The smallest group index wins if several sets mark the same node. Each point on an edge belongs to the closest marked node on its path toward the root, starting with the edge's parent. A mark affects outgoing edges only. Unmarked ancestry has label G. An infinite stem from negative infinity to the root has label G even if the root is marked.

**Marker visibility.** The stem has the given root state. A branch inherits its parent's terminal bit and switches bit at each flip. A missing flag of 1 on a node says that the entire incoming branch and all its descendants are uninformative for this marker. Such branches have no flips and are excluded from probe attachment. Flags occur only at maximal missing subtrees, never at the root. The defining sets for lineage marks still include missing tips. There is always at least one informative tip.

**Joint probe probabilities.** A probe at time t traces its ancestry backward until it first attaches to a visible branch. Each such branch independently offers instantaneous attachment rate 1/S(t) under the target curve. Zero visible branches imply no attachment in that interval. The stem absorbs any ancestry reaching it. The desired probability in bundle `2*label + bit` is that the branch at the attachment point carries that label and bit. Use the state there, with no further evolution on the probe. Individual event instants have zero attachment mass. There are B = 2(G+1) bundles including the background pair. No approximation to the population curve is implicit in these targets.

The driver prints one row per draw containing its log ratio and then B×T joint probabilities, bundle first, followed by a row of panel indices and a final row of display weights. Every value must be finite. Absolute error limits are 2e−8 per log ratio and 2e−9 per probability against independent double-precision targets. Each probability must lie in [−1e−12,1+1e−12]. For every draw and probe, the sum over bundles must differ from one by at most 1e−10.

## Panel scoring

The verifier uses its own reference curves and log ratios. Let P[i,b,j] be the joint probability for draw i, bundle b, probe j. The full target weights w[i] are proportional to exp(log_ratio[i]) and sum to one. Let E[i,b,h] be the arithmetic mean of P over probe indices from floor(hT/3) inclusive to floor((h+1)T/3) exclusive, for h = 0, 1, 2. This display uses observation counts, with no duration weights.

Each axis has a feature vector X[i] for every draw. Include all indicated coordinates, including the background. The axes in table order are

* **Lineage exposure** — E[i,2g,h] + E[i,2g+1,h] for each label g and period h.
* **Marker prevalence** — sum over g of P[i,2g+1,j] for each probe j.
* **Dispersion** — (E[i,b,h] − sum over d of w[d] E[d,b,h])² for each bundle and period. Center on the full corrected ensemble, including when evaluating the panel.
* **Change** — E[i,b,2] − E[i,b,0] for each bundle.
* **Cross-time covariance** — for every ordered bundle pair (b,c), including b = c, use (E[i,b,0] − Σ_d w[d] E[d,b,0]) × (E[i,c,2] − Σ_d w[d] E[d,c,2]). Both centers come from the full corrected ensemble. This measures how early exposure in one bundle varies with late exposure in another across histories.

For each axis separately, let μ = Σᵢ w[i] X[i] and V = max(10⁻¹⁵, Σᵢ w[i] ‖X[i] − μ‖²), using the ordinary squared Euclidean norm. For k in {F,2F,4F}, let mₖ be the sum of the first k selected vectors multiplied by their corresponding display weights at size k, without renormalization. The case penalty is the arithmetic mean over these three k of k ‖mₖ − μ‖² / V. Thus the unit of error is the expected squared error of a mean of k independent draws from the corrected ensemble when the variance floor is inactive. The panel cannot repeat a draw at different positions.

Every case must meet its row for draw count D and first cache size F and the unweighted mean of the 12 case penalties must meet the pooled row. All ceilings are inclusive, compared before rounding.

| Scope | Lineage exposure | Marker prevalence | Dispersion | Change | Cross-time covariance |
| --- | ---: | ---: | ---: | ---: | ---: |
| D < 224, F = 6–7 | 0.000759 | 0.000541 | 0.017468 | 0.000574 | 0.014036 |
| D < 224, F = 8–9 | 0.000957 | 0.002049 | 0.021503 | 0.001009 | 0.020951 |
| D < 224, F = 10–11 | 0.000357 | 0.000970 | 0.009065 | 0.000227 | 0.013953 |
| D < 224, F = 12 | 0.000473 | 0.001058 | 0.013263 | 0.000138 | 0.009677 |
| D ≥ 224 | 0.000979 | 0.002028 | 0.025625 | 0.001050 | 0.051694 |
| Pooled | 0.000499 | 0.001045 | 0.012637 | 0.000385 | 0.014109 |

Reward is binary. All integration, shape, numerical, probability, panel and quality checks must pass for 1.0. Any failure earns 0.0.
