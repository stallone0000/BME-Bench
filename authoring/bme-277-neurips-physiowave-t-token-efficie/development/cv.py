from pathlib import Path
import sys
s=Path("beforecv").read_text()
start=s.index('            rank = np.clip')
end=s.index('        ncal=')
s=s[:start]+'''            # Compare model orders by trimmed predictive error after
            # leaving each observed electrode out of its own prediction.
            def candidate(rank, w):
'''+''.join('    '+x+'\n' for x in s[s.index('            A = U'):s.index('            return A,w,noise2')].splitlines())+'''                score=np.quantile(loo[obs>0],.57)
                return score, (A,w,noise2,var,eye,rank)
            return min((candidate(k,w) for k in range(5,8)),key=lambda pair:pair[0])[1]

'''+s[end:]
Path(sys.argv[1]).write_text('\n'.join(l.rstrip() for l in s.splitlines())+'\n')
