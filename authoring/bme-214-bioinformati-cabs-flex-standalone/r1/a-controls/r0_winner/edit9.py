from pathlib import Path
path = Path('cluster.py')
source = path.read_text()
source = source.replace("""                    cov_error = (
                        (centered * p[:, None, None]).transpose(1, 0, 2).reshape(len(shift), -1)
                        @ centered.transpose(1, 0, 2).reshape(len(shift), -1)
                        - covariance
                    ) / scales[2] ** 2""", """                    scaled = centered * np.sqrt(p)[:, None, None]
                    by_residue = scaled.transpose(1, 0, 2).reshape(len(shift), -1)
                    cov_error = (by_residue @ by_residue.T - covariance) / scales[2] ** 2""")
path.write_text(source)
