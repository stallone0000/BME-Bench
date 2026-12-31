## Calibration history

Initial pilots measured section maxima. That statistic also rewarded a misplaced peak. The release measures axial error across the fastest reference decile. The inverse solution and numerical controls did not change during this revision. The two archives peak-pilot and core-pilot retain the pilot evidence. The first core calibration yielded five 1.0 rewards but some individual margins fell outside 15–24% (10.87–28.09%). They remained in the calibration population, including the extremes.

The final limits use all nine core cohorts for Jet and all twelve compatible cohorts for the five other metrics. Each limit targets 19.5% headroom on the calibration mean by regime and 18.1% pooled, with a development guard. See freeze_core.py and core_calibration.log. The release validation seed was drawn after freezing the table, solution and verifier. The table above reports both release cohorts separately. These empirical margins do not guarantee the same band for arbitrary future samples.

Development logs include a worker metadata error that stopped before scoring. Those trials were discarded. A preliminary wrapper also reported a parse error after writing calibration results when it was updated in place. Release runs snapshot inputs before launch. Their receipts use the corrected worker and completed wrappers.
