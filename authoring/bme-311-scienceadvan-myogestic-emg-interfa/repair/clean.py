from pathlib import Path
import os
p=Path(os.environ['t'])/'solution/filters.py'
s=Path('repair/v12.py').read_text()
s=s.replace('class Controller:', '''class Controller:
    """Estimate signed fields from calibration and control the four coupled drives."""''')
s=s.replace('        modes =','''        # Keep modes resolved above the noise and numerical tails of each fit.
        # The leading direction also supplies a finite fallback on silence.
        modes =''')
s=s.replace('        phase =','''        # Periodic translation in the spatial frequency domain. The row
        # transform treats each longitudinal column independently.
        phase =''')
s=s.replace('        self.mask = mask','''        """Cache the spatial operators for the currently usable electrodes."""
        self.mask = mask''')
s=s.replace('        template =','''        # Keep the signed covariance of every digit separate when scoring
        # a placement. A single span can fit aliases of neighboring fingers.
        template =''')
s=s.replace('        # Estimate independent background via high spatial frequencies.', '''        # Update the floor only for diffuse windows with high effective
        # spatial rank. A single spasm must not reset our noise estimate.''')
s=s.replace('        lost =','''        # Limit compensation to measured residual power. For small
        # mismatches descend the residual energy in log electrode gain,
        # shrinking back toward unit mean to preserve calibration scale.
        lost =''')
s=s.replace('        response = np.einsum','''        """Score nonnegative mixtures and penalize discontinuities in pose and placement."""
        response = np.einsum''')
s=s.replace('        b = self.b[k]','''        # Update spatial regularization from the current mixture and the
        # recent pose. Correct cross-talk using the actual transfer matrix.
        b = self.b[k]''')
s=s.replace('        innovation =','''        return self.command(instant)

    def command(self,instant):
        # Smooth power more strongly on noisy holds. Consistent innovations
        # open the bandwidth and a bounded trend leads the causal servo.
        innovation =''')
s=s.replace('        low =','''        # Interpolate from a feasible low drive to preserve component
        # slew limits when the aggregate budget binds.
        low =''')
p.write_text(s)
