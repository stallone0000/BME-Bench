# Release evidence

Use A-REPORT.md in the parent directory for the results and reproduction commands. The task directory is authoritative for the final implementation. The file locked.sha256 covers every task file relative to that directory. The completed author audits use audit_handoff.py and r1/check-results.py from the parent directory.

The four oracle receipts are final-dev, repeat-dev, final-fresh and repeat-fresh. The five control receipts use their control names. The replay directory is a second r0_winner run. The compound directory is an independent diagnostic for the fourth site. The ablation and final-physics directories contain additional checks. All run logs use the same Docker tag and thread budget.

The original directory retains a pre-edit backup. Pilot and intermediate runs remain for calibration history. The iterations directory holds development snapshots and one-off editing scripts that predate the release. They are historical records and can overwrite newer material if executed.
