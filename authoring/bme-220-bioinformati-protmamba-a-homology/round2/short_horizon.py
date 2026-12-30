from pathlib import Path
import shutil
a=Path(__file__).resolve().parents[1]
c=a/'a-controls'
d=c/'two_step_mpc'
shutil.copytree(c/'strong_competent_baseline',d,dirs_exist_ok=True)
p=d/'kernel.cpp'
s=p.read_text()
i=s.index('                // Two-step receding')
j=s.index('                for(int r=std::min',i)
s=s[:i]+'''                // Use the measured costs over two further tokens.
                // Initialize the truncated value function at zero.
                Matrix h{};
'''+s[j:]
p.write_text(s)
