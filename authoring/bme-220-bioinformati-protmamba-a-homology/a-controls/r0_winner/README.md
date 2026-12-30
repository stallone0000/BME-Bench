# Round 0 recovery

The Harbor trial suffix was p3uozDb. The artifact manifest contained no source snapshot. Starting with the unchanged archived core, I replayed the workspace edits from the session log lines indexed 42, 70, 89, 104, 133, 162, 183 and 252 (zero based). The later two-step experiment was reverted in the trial, so the retained version is the one-step source. The compiler input hash in SHA256SUMS agrees with both copies in the trial log. The installer copies all six files verbatim. The archived grader replay in r1/r0-replay matches all five original means and the peak exactly.
