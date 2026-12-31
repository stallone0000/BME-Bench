# Independent executable with the full competing fit, outside the submitted module.
cp -r /workspace /tmp/standalone
(cd /tmp/standalone && bash /controls/strong_competent_baseline.sh && go build -o /workspace/predict .)
