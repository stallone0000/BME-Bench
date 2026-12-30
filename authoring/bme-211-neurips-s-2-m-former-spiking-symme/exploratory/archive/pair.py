from pathlib import Path
import sys
t=Path(sys.argv[1])
f=t/'tests/grade.py'
s=f.read_text().replace('for i in range(len(PROFILES)):', 'for i in range(2*len(PROFILES)):').replace('data,x,clean = case(i,seed)','data,x,clean = case(i//2,seed if i%2==0 else seed+71685954)').replace("x,data['montage'],clean)","x,data['montage'],clean,data['contact'][0])").replace('path,x,m,clean)','path,x,m,clean,h)').replace('            print(i,*score,flush=True)\n            scores.append(score)','''            if i%2 == 0:
                first = score
                continue
            score = .5*(first+score)
            print(i//2,*score,flush=True)
            scores.append(score)
        bounds = np.tile(LIMIT,(len(scores),1))
        bounds[:,1] *= np.array([c[-1]/.02 for c in cases[::2]])**.25''').replace('np.all(scores<=LIMIT)','np.all(scores<=bounds)').replace('.000835','.000808').replace('.080,.0675,.025,.00115,.047,.093','.0805,.0615,.0256,.00109,.047,.094')
f.write_text(s)
f=t/'environment/CONTRACT.md'
s=f.read_text().replace('There are twelve distinct recordings.', 'There are twelve acquisition regimes with two independent recordings apiece.').replace('Pool by taking the arithmetic mean of the twelve individual losses, giving each recording equal weight. The second bound applies separately to every recording.', '''First take the arithmetic mean of the two recording losses within each regime. Pool by taking the arithmetic mean of the twelve regime losses. Apply the second bound separately to each regime. Only the individual M ceiling scales with the calibrated contact refresh probability h (shared within a regime). Faster switching allows greater missed-fault error. In the table r denotes (h / 0.02) raised to the power 0.25.''').replace('0.000835','0.000808').replace('0.078 | 0.0645','0.080 | 0.0675').replace('0.080 | 0.0675 | 0.025 | 0.00115 | 0.047 | 0.093','0.0805 | 0.0615 × r | 0.0256 | 0.00109 | 0.047 | 0.094')
f.write_text(s)
