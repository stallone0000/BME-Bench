## Calibration history and limitations

The nonoverlapping challenge set at 860320 was first evaluated after
freezing the inverse code, then used with development measurements to
calibrate limits. Those initial results are in bank2 and freshcheck.
Calibration is empirical. The two evaluations are not independent
estimates of success on arbitrary new seeds.

An extra set at 628410 exposed a numerical problem in the contact prior
when local weights approached zero. The stable fit puts the prior diagonal
in the denominator and centers the log density before exponentiation.
The original failure is retained in holdout. Final trials use the stabilized
fit on every heart.

The pre_response folder retains the previous loss definition and runs.
On a separate test at 441930 two hearts exceeded the former individual
gain ceiling of 2.74 percentage points. Weakly traversed sectors could
have substantial parameter error despite accurate full rapid fields.
The final contract therefore adds a physical check on the six calibration
wavefronts under the reported parameters. It retains the pooled gain
ceiling of 1.43, and replaces the individual gain ceiling with simultaneous
bounds of 4.9 percentage points on gain RMS and 0.245 ms on full rapid
field RMS. The pooled recovery axis takes the maximum within each heart,
so a high gain error cannot be canceled by a small field error. The
physical scaling factors are benchmark utility weights, without clinical
interpretation. No hearts were filtered, substituted or excluded. The
full-regime and pooled metrics in the table are the binding scopes. Raw
component errors and the individual regime rows are retained in each
results.json.

The labels blind and holdout2 in the final runs refer to replays of those
diagnostic draws. They were known during revision. The unseen draw at
580710 was reserved until the final source, thresholds and verifier were
frozen in final.sha256.

The 15–24% calibration target holds on every continuous gate on the
two primary suites. It does not hold uniformly on the additional draws.
The final untouched draw passed 46/46. Its pooled conduction and gain
margins were 12.65% and 10.75%. Its maximum conduction and recovery
margins were 27.80% and 6.49%. Of the earlier stress replays, 441930
had a nonbinding maximum conduction gap of 41.15% and 628410 had an
8.12% pooled conduction gap. These are significant cohort effects. Do
not treat the primary margins as a guarantee for arbitrary reseeding.
No limits were changed after the final validation draw.
