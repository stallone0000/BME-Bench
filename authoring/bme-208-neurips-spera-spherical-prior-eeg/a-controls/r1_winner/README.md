# Recovered winning overlay

Source is the successful attempt ending in 3pJEkVG. Use the archived round-1 starter for the two extension files. I extracted the shell edits and patches from the trajectory in zero-based tool call order (including wait calls), decoding the JavaScript string escapes and leaving out tests and temporary backup copies. Replay 4.sh, 5.sh, 6.patch, 10.sh, 13.sh, 15.patch and 20.patch in numeric order with the patch tool for the .patch files. The first attempted drive rewrite in 5.sh matched nothing. The following patch performed it.

The trajectory final wc gives 19521 bytes for encoder.py, 16243 for recovery.py and 4729 for spatial.py. All three match. The runner copies these files directly. There is no interface adapter. Harbor retained an edit trace and byte counts, not an exported final filesystem.
