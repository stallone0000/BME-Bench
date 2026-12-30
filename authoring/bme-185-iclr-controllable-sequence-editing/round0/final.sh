#!/bin/bash
set -e
A=$(dirname "$0")
for suite in stress dev; do
  for i in 1 2; do bash "$A/check.sh" oracle "$suite" "$i"; done
done
