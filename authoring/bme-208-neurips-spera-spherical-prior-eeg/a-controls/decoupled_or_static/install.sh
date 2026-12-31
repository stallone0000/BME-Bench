# Keep all route and fault models, but anchor the cap at the original grid.
sed -i 's/r\["cap"\]/r["xyz"]/g' eeg/inference.py
