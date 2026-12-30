#!/bin/bash
set -eu
here=$(dirname "$(realpath "$0")")
cp "$here"/*.py /workspace/
