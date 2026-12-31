from pathlib import Path
s=Path('v4').read_text().replace('        ref = r\n','        response = y\n        ref = r\n').replace('path = trajectories(y, ref','path = trajectories(response, ref').replace('                var = np.mean', '''                # Filtering and a moving channel don't commute. Subtract
                # the commutator estimated from the preliminary response.
                predicted = project(air - leak*lung, path, taps)
                response = y + project(ref, path, taps) - np.convolve(predicted,kernel,'same')
                var = np.mean''').replace('np.clip((.65/max(rate,.1))**5,.08,15)','np.clip((.54/max(rate,.1))**6,.015,30)').replace('900.]+[5000.', '600.]+[3600.')
Path('v5').write_text(s)
