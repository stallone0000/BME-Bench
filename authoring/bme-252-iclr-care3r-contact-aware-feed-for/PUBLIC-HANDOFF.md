# Public handoff

Paths are relative to the task directory. SHA-256 covers all public files, including the Docker context. The build copies only the Python files and the contract. One smoke fixture checks import, shape and finiteness.

Reviewed every file for attribution and identity leaks. No paper or repository identifiers, author names, URLs, private names, host or group identifiers, shared-storage paths or mirror addresses were found. There are no packed files, symlinks or binary payloads. Private source records and control programs remain outside the task.

~~~text
1638a8435a2f3eed83a1e52b95ade774146b5d9fb21091d5dfa21f199416b72e  environment/CONTRACT.md
28bc40162d4d527c7c535b5393519d1bb6c92462f5dbd7582ac046e1cc3e55f9  environment/Dockerfile
99d68ef22ce81595c000cf03e8771f5c2dc2a56120582056d99f97221e348364  environment/fusion.py
29bd8211d9be6682f4aeab70340342a1fd38ed627e9a6a702f7c149664197da2  environment/prepare.py
32c27651a44c0138283f6e4fc79a44aa6be57bcc5281228f8cdf9aed86f2c8e0  environment/smoke.py
c0343cd79f5c6a3cec59af7ad0241390f766c5205f1268e13f8442c667ec5f3b  instruction.md
2e4f0814480b0732bac87821327d98d45c169dba4d5af44488b2df48efc25964  task.toml
~~~
