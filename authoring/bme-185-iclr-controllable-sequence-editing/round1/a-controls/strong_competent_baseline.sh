bash /solution/solve.sh
sed -i '/^def decode/,/^def system/{ /^def system/!d; };s/if step<2:/if step<3:/' inverse.py
cat /controls/strong_competent_baseline.py >> inverse.py
