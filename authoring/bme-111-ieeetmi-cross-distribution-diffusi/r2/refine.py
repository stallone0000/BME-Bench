from pathlib import Path
s=Path('pilot/recover.py').read_text()
s=s.replace('image = smooth(f,h)*mask','image = smooth(f*support,h)*mask').replace('grad = smooth(gx*mask,h)','grad = smooth(gx*mask,h)*support').replace('    start = np.concatenate','''    support = mask if stage < 2 else smooth(z,h) > .025
    start = np.concatenate''').replace('self.material = unpack(res.x).copy()', 'self.material = unpack(res.x)*support')
s=s.replace('for i in range(5):','''body = (goal>.025)
        normal = self.AT(self.A(body.astype(float))).clip(50.)
        for i in range(4):''').replace('out = np.clip(out-error+.45*error[::-1]*(out[::-1]==0),0.,2.5)*mask','''            # Preserve section contrast and redistribute clipped residuals
            # along the rays crossing tissue.
            offset = (error-out).clip(0.)
            change = .36*offset[::-1]*body
            spill = self.AT(self.A(offset+change))/normal
            out = np.clip(out-error+change-.85*spill*body,0.,2.5)*mask'''.lstrip())
s=s.replace('[130,170,180,230] if follow else [270,350,410,500]','[110,120,130,150] if follow else [230,285,300,340]')
Path('refine/recover.py').write_text(s)
