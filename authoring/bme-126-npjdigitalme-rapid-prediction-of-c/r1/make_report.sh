#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
{
  cat intro.md
  echo
  python3 report_tables.py
  echo
  cat findings.md
  echo
  cat calibration.md
  echo
  echo 'Additional draws are listed in conduction, recovery, timing and deflection order. Their margins are diagnostic.'
  echo
  python3 supplementary.py
  echo
  cat reproduce.md
} > report.md
cp report.md ../A-REPORT.md
