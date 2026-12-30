from pathlib import Path
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('Paired fragment and inheritance','Barcoded fragment and inheritance')
s=s.replace('then N fragment records','then a partition table, then N fragment records')
s=s.replace('* There are L diploid','''The partition table contains consecutive records until their counts total exactly N. Each record has the form

```text
count collision capture[0] ... capture[L*H-1] switch_prob[0] ... switch_prob[count-2]
```

A record covers the next `count` fragment rows, all from one member, in physical subspot order. Count ranges from 1 to 16. The last array is empty for a singleton. Each capture efficiency is in [0.1,10], collision in [0,1] and each switch probability in [0,0.5]. These calibration values, partition sizes, member IDs and qualities are supplied covariates. Their distributions do not depend on the hidden genotypes or template choices.

* There are L diploid''')
s=s.replace('Frequencies are positive','Frequencies are at least 0.001')
s=s[:s.index('* Conditional on the family')]+'''* Conditional on the family and covariates, partitions are independent. A template draw is from the member's 2L physical copies with replacement. Write d_j for the number of those copies in column j and a_j for this partition's capture efficiency. The draw has probability d_j a_j / (sum over k of d_k a_k) for column j. Equal DNA strings do not merge columns. There is no quota per locus.
* With probability 1 − collision there is one template for the entire partition. Otherwise there are two independent template draws. A doublet can have the same label twice. In a doublet, the first fragment uses either template with equal probability. Between fragments i and i+1 within this partition, independently flip the template index with probability switch_prob[i], or keep it otherwise. A return to a template always restores its original column. The two draws are fixed for the partition. No third source is possible. Both mates always use the same template.
* Fragments represent independent sublibrary draws from amplified material given their source columns. Starts and spans can recur. Subspot order is distinct from base coordinate order.
'''+s[s.index('* Both ends'):]
s=s.replace('1–450','1–3600')
s=s.replace('normalized evidence matrix. Return','''normalized evidence matrix. The `partitions` vector contains the table in order, with `begin` equal to the zero-based global index of its first fragment within the family. Return''')
s=s.replace('Probability ties are legal.', '''Probability ties are legal. Two adjacent fragments within a partition must have equal origin probabilities in every column to absolute tolerance 0.000001 whenever collision is zero or their connecting switch probability is zero. Such pairs necessarily share one origin.''')
s=s.replace('All five','All six').replace('| Transmission | Every','''| Mixed | Same as Path for fragments with at least one adjacent switch probability ≤ 0.01 in their partition, provided at least two distinct true columns occur among the partition's fragments. Count each eligible fragment once. |
| Transmission | Every''').replace('have minor-path observations','have both minor-path and Mixed observations')
s=s[:s.index('| Scope |')]+'''TABLE

## Execution and verification

Reward is 1 only if integration, execution, probability checks and all 42 accuracy limits pass. Any failure yields 0. Limits apply before display rounding. The verifier checks repeated execution of a family and its inclusion between two other families for per-entry absolute differences at most 1e-12. Unscored stress inputs check output validity and locked links and may use extreme legal values, repeated sequences, fixed starts and atypical read combinations. They are not random draws for accuracy estimation.

Each scored regime is one process invocation with 3600 families. The verifier runs up to two invocations concurrently on two CPU cores. Compilation has a 120 s limit. Each invocation including an unscored probe has a 150 s limit, 2700 MiB address-space limit and 192 MiB output file limit. The internal elapsed-time limit through scoring is 580 s including compilation, probes, data generation and all regimes. The outer verifier timeout is 600 s. Container memory is 4096 MiB. Do not use a GPU.
'''
p.write_text(s)
