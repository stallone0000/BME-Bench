# Recovered Round 0 submission

The trial is `bme-sol-bme-198-miccai-2-tokeniz-r0-a1-1798619073/bme-198-miccai-2-tokenizer-diffe__kT8cErK`. The artifact manifest had no code payload. The three files in codec/ are the recovered submission. The installer checks all three digests and copies the files unchanged. No extra interface adapter is used.

Recovery used the archived starter, eight recorded writing commands and ten patch operations in order. The replay script extracts the file-edit portions of those specific commands, leaving out diagnostic processes. Its inputs come from the original local job and should be trusted before re-execution. The recorded final function lines 108, 73 and 309 match. The script is archival and no extraction step is needed to run the controls.

The private check.py compares each original full-precision score in the Harbor results with the Docker archive replay under logs/archive. All 48 match. See logs/r0_winner for the same three files under the four-phase grader.
