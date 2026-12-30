# Winner recovery

The Harbor job and trial are recorded in verify.py. The artifact manifest lacked the workspace. The archived trajectory instead has all successful writes to the two Python files. In zero-based steps 10, 11, 34, 40, 44, 53 and 55, decode the JavaScript command template strings, retain the workspace writes and their prefix assertion, and omit the diagnostic runs. The temporary prefix check uses a local copy. replay.sh stores those edits. To reproduce, copy encoder_original to encoder.py in a scratch directory and run bash on replay.sh there. The original file is the archived starter. The installer copies the two resulting Python files unchanged.

Use the authoring run wrapper from its directory after building the image. The following command reproduces the positive control against the archived tests.

```sh
./run bash -ec 'bash /controls/r0_winner/install; python3 /old/grader.py /tmp/out /tmp/rew; cat /tmp/out' > r1-evidence/replay.json
python3 a-controls/r0_winner/verify.py
./controlcheck r0_winner r0_winner
```

All displacement-zero calls still identify their own row. Every former 0–71 code is legal and the identity assignment conserves fields. The check on the new assay therefore measures accuracy directly.
