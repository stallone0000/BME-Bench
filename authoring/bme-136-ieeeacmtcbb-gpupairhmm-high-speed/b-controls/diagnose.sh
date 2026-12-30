#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
b=authoring/$id/b-controls
sed '/^std::vector<int> partition.*{/a\    if(panel.size()<=16){std::vector<int> c; for(auto\& s:panel)c.push_back(s.size()/2); return c;}' tasks/$id/solution/plan.inc > "$b/diagnosis.inc"
bash "$b/replay.sh" diagnosis
