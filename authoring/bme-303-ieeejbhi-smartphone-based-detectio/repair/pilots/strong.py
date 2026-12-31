from pathlib import Path
p=Path('../a-controls/strong_competent_baseline/recover.txt')
s=p.read_text().replace('        def fit(reference, short):','''        # Nearly proportional microphones imply no useful room excitation.
        if np.std(r - leak*x) < .05*np.std(x):
            return self.align(phone[:1])[0]

        def fit(reference, short):''').replace('        return self.align(signal.resample_poly(y * scale, 12, 1)[None])[0]','''        power = np.mean((r-leak*x).reshape(-1,40)**2,axis=1)
        confidence = np.repeat(np.clip(1-4*np.quantile(power,.15)/(power+1e-10),0,1),40)
        clean = x + confidence*(y-x)
        return self.align(signal.resample_poly(clean * scale, 12, 1)[None])[0]''')
p.write_text(s)
