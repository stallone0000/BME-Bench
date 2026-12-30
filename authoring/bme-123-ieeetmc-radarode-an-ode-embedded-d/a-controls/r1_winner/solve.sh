#!/bin/bash
set -eu
cp "$(dirname "$(realpath "$0")")"/nets/*.py /workspace/nets/
