# Recovery of the original submission

The trial ending in HR7p8on retained the complete agent trajectory. With zero-based step numbering in agent/trajectory.json, step 9 supplies the two extension tails. They were appended to the fixed archived modules. Step 10 supplies recovery.py. Steps 25, 26 and 32 supply the three ordered patches. No adaptation or wrapper is used. Run the r0_winner case with run-r1.sh. The r0-recheck suite uses the archived verifier.

The replay on 120 original recordings reproduces all six pooled scores in the original verifier/results.json at its recorded precision. Logs for both task versions are in logs/r1. SHA-256 digests follow.

ff3821036563b7aeeeb4e302fbcdf24e98c58f97d8b9a96b1897c2f8939f9fd9  encoder.py
9e232562b6a313278e1455b507ebc460daf3cd73aecf4784aecd68ac1584df45  recovery.py
ad940ca31fde827538386b20701a46b7014adc39efaf9107c5cc4949f59a0b96  spatial.py
