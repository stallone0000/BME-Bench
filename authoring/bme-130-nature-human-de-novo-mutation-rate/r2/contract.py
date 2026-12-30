from pathlib import Path
import os
source=Path('../../easy-pool')/(os.environ['id']+'__round-1')/'environment/CONTRACT.md'
s=source.read_text()
s=s.replace('co-located.', 'co-located in a core, plus separate flanking information.')
s=s.replace('Side-specific chance of a change','Side-specific chance of a backbone change')
s=s.replace('| phase |','''| peer | T,N,2 | Index of another sibling for a flanking comparison, even when missing |
| contrast | T,N,2 | Change of flanking sharing status relative to peer, −1 missing |
| focus | T | Child index for a conversion candidate window, −1 outside |
| start | T | Chance of tract onset if none yet in this window |
| paternal | T | Chance that a tract starting here affects the paternal side |
| extend | T | Chance an established tract continues into this row |
| phase |''')
s=s.replace('Pre-assay probability of a new event per child at this locus','Probability of an independent new event if the parental variant was not transmitted')
s=s.replace('Conditional probability that an event changes the paternal copy','Paternal probability for an independent event')
s=s.replace('| depth |','''| candidate | T | Proposed signed parental variant, class 1–12 |
| mosaic | T | Probability this candidate is real |
| allele | T | Probability a real variant resides on listed allele 0 of that parent |
| fraction | T | Transmission probability given a real variant and inheritance of its carrier allele |
| recur | T | Probability of a second change on transmission of a changed copy to an offspring |
| depth |''')
s=s.replace('| desc |','''| trace | T,2 | Offspring marker reporting the canonical donor index of the transmitted copy, in tracking order, −1 missing |
| desc |''')
s=s.replace("Each child's initial homolog", """### Backbone and core transmission

Use canonical index 0 for A or C and 1 for B or D. Let H be the flanking crossover map (the backbone). Each child's initial backbone homolog""")
s=s.replace('The assembly can disagree', '''For each t > 0, child j and side, let X(j) denote the bit indicating a backbone change on that interval and side. Flanking markers outside the conversion targets assay whether two siblings changed their sharing status. Each available `contrast[t,j,side]` reports X(j) XOR X(k) where k is `peer[t,j,side]`, inverted with probability 0.024. Row 0 is missing. Repeated or reciprocal comparisons use independent assays. These reports are unaffected by assembly reversal or conversion.

Each maximal run with `focus` ≥ 0 is a candidate window of at least two rows for one fixed child. Windows are separated by at least one outside row. The following law applies independently in each window and independently of the backbone.

* At most one contiguous non-crossover gene conversion tract can occur. Until a tract starts, the chance of starting at row t is `start[t]`. This is zero on the last row and outside windows. A window may contain no tract.
* At onset choose the paternal side with probability `paternal[t]`, maternal otherwise. The same side is affected from onset through the next row inclusive. For each subsequent row t still in that window, if the tract has continued through t−1, it continues through t with probability `extend[t]`. The first failure ends it before t. It cannot restart. A tract never continues beyond its window.
* The canonical donor D is H complemented on the affected child, side and tract rows only. All core markers and lengths, including material passed to the next generation, derive from D. The required origin and change probabilities refer to D. A simultaneous backbone change and tract boundary on the same child and side cancel in the change indicator. The backbone continues evolving during the tract.

### Assembly and informative markers

The assembly can disagree''')
s=s.replace('The required origin and crossover probabilities always refer to canonical homologs.', 'The local inherited index is D XOR F.')
s=s.replace('At a repeat the two', '''### Repeat mutation and parental mosaicism

At a repeat the two''')
s=s.replace('Each child inherits one length from each parent. At most one new mutation occurs in the pair per child and row. Occurrences are independent across siblings and rows given `risk`. Class 0 means unchanged.', '''Each child inherits one listed allele per parent using its local inherited index and the shared assignment. The parental lengths describe the reference copies before any mosaic change. At most one mutation is present relative to these copies per child and row. Class 0 means unchanged.''')
s=s.replace('with respective conditional probabilities 0.06, 0.14, 0.30, 0.30, 0.14, 0.06.', 'for classes in increasing order.')
s=s.replace('All assay errors below', '''At each row a separate parental screen nominates `candidate`. Condition on that class and the supplied probabilities. With probability `mosaic` a germline clone carries that change. If real, it resides on the indicated parent's listed allele 0 with probability `allele`, allele 1 otherwise. These choices are shared by all siblings, independent across rows and independent of length assignment. Tied lengths still have distinct listed identities.

For each child inheriting that carrier allele, independently transmit the change with probability `fraction`. If transmitted, the child's class is `candidate`. For every other child, including those who failed this draw or when the clone is absent, draw an independent event with probability `risk`. If it occurs choose the father with probability `father` and the mother otherwise. Conditional on either side, the six step probabilities in class order are 0.06, 0.14, 0.30, 0.30, 0.14, 0.06. An independent event can also equal the candidate. All supplied clone and event priors precede the child and offspring observations.

### Diploid and spanning assays

All assay errors below''')
s=s.replace('For each child in `tracked`','### Offspring transmission\n\nFor each child in `tracked`')
s=s.replace('An available `desc` measures the true post-event length on that transmitted side with the same single-length error law at q = 0.04, including the uniform component, with no further mutation, bias or dropout. The marker and length have independent errors and availability need not coincide.', '''An available `trace[t,k]` reports D for child `tracked[k]` on the side passed to its offspring, inverted with probability 0.037. It reports index 0 for A or C and 1 for B or D.

If the transmitted copy is the one changed in the child, with probability `recur[t]` it changes by one more motif copy in the offspring. Conditional on this second change, its sign agrees with the first change with probability 0.82 and is opposite otherwise. No other offspring mutations occur. An available `desc` measures the resulting length with the single-length error law at q = 0.04, including the uniform component, with no bias or dropout. The second change is excluded from the child's target even if it reverses the first change. The two markers and the length have independent measurement errors and availability need not coincide.''')
s=s.replace('probability of a change of homolog','probability of a change of canonical donor').replace('180 chromosomes','168 chromosomes').replace('all five inclusive','all six inclusive').replace('**Crossover**','**Change**')
s=s.split('| Scope |')[0]+'''* **Recurrence** measures family burden for the nominated class. For each row with V > 0 valid children, let P be the sum of their probabilities for `candidate[t]` and E the number whose actual class equals that candidate, regardless of mechanism. Sum (P−E)²/V across rows and divide by the sum of V. Each chromosome contributes its own rows. There is no square root.

| Scope | Inheritance | Change | Event | Call error | Rate | Recurrence |
|---|---:|---:|---:|---:|---:|---:|
'''
Path('environment/CONTRACT.md').write_text(s.replace('bands.\n\n*','bands.\n*'))
