#!/bin/bash
sed -i '/^# === TRACKING EXTENSION ===/q' action_utils.py
cat /controls/strong.py >>action_utils.py
