# Public file inventory

Relative paths from the task root. SHA-256 over the exact bytes. Inspected all 17 task files, including private tests and solution, for publication identifiers, attribution, repository links, host identifiers, local paths and mirror names. Zero provenance or anonymity leaks found. All files are plain text. One synthetic interface smoke, no packaged data. Use is subject to the private license note in PROVENANCE.md.

```text
e61b09a42a17bb9d7b1a1c86ab46e416aa7b409e9c9419797d9e42d696a7fc86  environment/CONTRACT.md
3c899397555d9d2b9203613c618e1d2f87a28372e5e8b623cf74166d020b793c  environment/Dockerfile
c16a7e3db377d93960dd681146c6afcaa659874c2612d5b208e6ec3ac3f08f18  environment/frontend.py
4a49fb4eb350497b6a3cbcbe08dfadc400aeeaa9b948eb5297380dadb8e7dea5  environment/pipeline.py
0e56a91853fc57aed40833d22879af86632cba46683d52a495119dc70fbcbfd9  environment/smoke.py
c1d98b186178c0e86e22ca66b8d34be0bf75651cc71d1f145715fb85128ac36e  environment/utils_detector.py
42d00b303896ff34cc9372997891e2adc833bfb7f7018ef65c25ee8b76128864  environment/utils_feature.py
ced3aed28f2b4da90ea7d5ac51705dc6819759a8dca2739f8a31536373a8cb57  environment/utils_filter.py
fc0a39ad90c39a9954c7b51120eed645faee7bbd49ccfefb93fe204a053c0f11  instruction.md
29d2729a0fa1a8db8989a11df0eb8b7cbd982703cb4e2b4b303532f78e52258a  task.toml
```

## Editable feature boundary

The prefix before `def review(` contains 1686 bytes. Its SHA-256 is `d949a7a7e85af6cc52db231ad7798a55b5169cfbb60fc45f83be08e6142ecc78`. The starter includes the math import and the smoke check exercises the spectrum helper on its single clip.
